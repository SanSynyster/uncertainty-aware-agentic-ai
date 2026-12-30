"""Fresh HotpotQA replication sampling and offline requirement-guided retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .contracts import EvidenceReference
from .evaluation_runner import EvaluationCase
from .evidence_context import format_source_sentence
from .orchestration import forced_follow_up_query
from .retrieval_bm25 import BM25Retriever
from .structured_requirements import _binary_metrics
from .uncertainty import _overlap, _word_tokens

PINNED_DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
PINNED_DATASET_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
REPLICATION_SELECTION_VERSION = "UA-003F-FRESH-DOC-DISJOINT-300-v1"
HISTORICAL_SELECTION_VERSION = "UA-003F-HISTORICAL-PINNED-POPULATION-v1"


def normalized_document_title(identifier: object) -> str:
    """Use the established grouping normalization for sentence-level IDs."""
    return str(identifier).split("::sentence:", 1)[0].casefold().strip()


def _case_titles(row: Mapping[str, Any]) -> set[str]:
    context = row["context"]
    return {normalized_document_title(title) for title in context["title"]}


def collect_historical_hotpot_population(
    repository_root: Path, dataset_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Collect question IDs and source titles from completed historical populations.

    Selection manifests and execution ledgers are scanned, while the unexecuted
    UA-004D draft selection is deliberately excluded. Source attribution is kept
    per ID so the resulting manifest can be audited without model outputs.
    """
    rows_by_id = {str(row["id"]): row for row in dataset_rows}
    local_root = repository_root / "evaluations" / "local_llm_runs"
    source_by_internal_id: dict[str, str] = {}
    ua003a_observations = local_root / "ua003a/primary_qwen3_4b_240x2/observations.json"
    if ua003a_observations.is_file():
        payload = json.loads(ua003a_observations.read_text(encoding="utf-8"))
        for row in payload.get("observations", []):
            if isinstance(row, Mapping) and row.get("question_id") and row.get("source_question_id"):
                source_by_internal_id[str(row["question_id"])] = str(row["source_question_id"])

    attribution: dict[str, set[str]] = {}
    files_scanned: set[str] = set()

    def add(raw: object, source: str) -> None:
        if not isinstance(raw, (str, int)):
            return
        value = str(raw).strip()
        if not value:
            return
        value = source_by_internal_id.get(value, value)
        if value in rows_by_id:
            attribution.setdefault(value, set()).add(source)

    # All saved execution ledgers are evidence of exposure. Restrict fields to
    # identity-bearing names and avoid collecting arbitrary corpus document IDs.
    for path in local_root.rglob("*.jsonl"):
        rel = str(path.relative_to(local_root))
        if "ua004d" in rel or "confirmation" in rel:
            continue  # prepared UA-004D population has not been executed
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, Mapping):
                    for key in ("source_question_id", "question_id", "source_id"):
                        if key in row:
                            add(row[key], rel)
            files_scanned.add(rel)
        except (OSError, json.JSONDecodeError):
            continue

    # Dataset-selection manifests and explicit experiment selection/exclusion
    # lists are collected recursively, retaining the originating file.
    candidate_json = list(local_root.rglob("*.json")) + list(
        (repository_root / "experiments" / "configs").glob("*.json"))
    excluded_unexecuted = {"ua004d_independent_confirmation_v1.json"}
    for path in candidate_json:
        rel = str(path.relative_to(repository_root))
        if path.name in excluded_unexecuted or "ua004d" in rel or "confirmation-model" in rel:
            continue
        # This correction file records the historical selection discrepancy but
        # its comprehensive selection was only prepared, not exposed. Its 17
        # missed smoke IDs are the only additional exposure records it supplies.
        if path.name == "ua003f_selection_corrections_v1.json":
            try:
                correction = json.loads(path.read_text(encoding="utf-8"))
                for value in correction.get("missed_smoke_question_ids", []):
                    add(value, rel + ":missed_smoke_question_ids")
            except (OSError, json.JSONDecodeError):
                pass
            files_scanned.add(rel)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        def visit(value: object, key: str = "") -> None:
            normalized = key.casefold()
            relevant = normalized in {
                "question_id", "source_question_id", "source_id", "selected_question_ids",
                "selection_source_ids", "selected_source_ids", "excluded_source_ids",
                "excluded_prior_question_ids", "question_ids", "case_id", "case_ids",
                "selection_case_ids", "selection_ids", "cases",
            }
            if normalized in {"excluded_title_overlap_question_ids", "comprehensive_only_question_ids"}:
                relevant = False
            if relevant and isinstance(value, (str, int)):
                add(value, rel)
            elif isinstance(value, Mapping):
                for child_key, child in value.items():
                    visit(child, str(child_key))
            elif isinstance(value, list):
                for child in value:
                    visit(child, key)
        visit(payload)
        files_scanned.add(rel)

    ids = set(attribution)
    title_question_ids: dict[str, set[str]] = {}
    for qid in ids:
        for title in _case_titles(rows_by_id[qid]):
            title_question_ids.setdefault(title, set()).add(qid)
    return {
        "question_ids": sorted(ids),
        "id_sources": {qid: sorted(sources) for qid, sources in sorted(attribution.items())},
        "normalized_titles": sorted(title_question_ids),
        "title_question_ids": {title: sorted(qids) for title, qids in sorted(title_question_ids.items())},
        "files_scanned": sorted(files_scanned),
    }


def prior_hotpot_exclusions(repository_root: Path, dataset_rows: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str], dict[str, int]]:
    """Backward-compatible exclusion tuple backed by the complete collector."""
    manifest = collect_historical_hotpot_population(repository_root, dataset_rows)
    source_counts: Counter[str] = Counter()
    for sources in manifest["id_sources"].values():
        source_counts.update(set(sources))
    return set(manifest["question_ids"]), set(manifest["normalized_titles"]), dict(source_counts)


def _evaluation_case_from_row(row: Mapping[str, Any], *, dataset_version: str) -> EvaluationCase:
    docs = tuple({"id": f"{title}::sentence:{index}",
                  "text": format_source_sentence(str(title), str(text))}
                 for title, sentences in zip(row["context"]["title"], row["context"]["sentences"], strict=True)
                 for index, text in enumerate(sentences))
    sf = row["supporting_facts"]
    support = tuple(f"{title}::sentence:{int(index)}" for title, index in
                    zip(sf["title"], sf["sent_id"], strict=True))
    qid = str(row["id"])
    return EvaluationCase(case_id=qid, dataset_id="hotpotqa-distractor-validation",
        dataset_version=dataset_version, question=str(row["question"]), corpus_ref=qid, documents=docs,
        reference_answers=(str(row["answer"]),), answerable_from_complete_corpus=True, required_facts=None,
        supporting_evidence_sets=None, annotated_supporting_evidence=support,
        category=f"{row['type']}/{row['level']}", expected_evidence_available=True,
        annotation_limitations=("Supporting-fact annotations may be incomplete.",
                                "Retrieval is restricted to supplied distractor contexts."))


def _read_pinned_hotpot(path: Path) -> tuple[list[Mapping[str, Any]], str]:
    import pyarrow.parquet as parquet

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PINNED_DATASET_SHA256:
        raise ValueError("HotpotQA file does not match the pinned validation artifact")
    rows = parquet.read_table(path).to_pylist()
    if len(rows) != 7405:
        raise ValueError(f"Expected 7,405 pinned rows, found {len(rows)}")
    return rows, digest


def select_historical_hotpot_cases(path: Path, selection_manifest: Path) -> tuple[dict[str, Any], list[EvaluationCase]]:
    """Reconstruct the exact original 300-question population from its pinned ID manifest."""
    rows, digest = _read_pinned_hotpot(path)
    pinned = json.loads(selection_manifest.read_text(encoding="utf-8"))
    if pinned.get("source_sha256") != digest or pinned.get("dataset_revision") != PINNED_DATASET_REVISION:
        raise ValueError("Historical selection manifest does not match the pinned HotpotQA artifact")
    ids = [str(value) for value in pinned.get("selected_question_ids", [])]
    by_id = {str(row["id"]): row for row in rows}
    if len(ids) != 300 or len(set(ids)) != 300 or any(qid not in by_id for qid in ids):
        raise ValueError("Historical selection manifest must contain 300 unique available question IDs")
    selected_rows = [by_id[qid] for qid in ids]
    counts = Counter(str(row["type"]) for row in selected_rows)
    if counts != Counter({"bridge": 150, "comparison": 150}):
        raise ValueError("Historical selection manifest is not balanced 150/150")
    seed = str(pinned.get("selection_seed", REPLICATION_SELECTION_VERSION))
    cases = [_evaluation_case_from_row(row,
        dataset_version=f"{PINNED_DATASET_REVISION}:{path.name}:{seed}") for row in selected_rows]
    metadata = {key: pinned[key] for key in (
        "source_sha256", "dataset_revision", "source_split", "selection_seed",
        "excluded_prior_question_ids", "excluded_title_overlap_question_ids",
        "prior_question_counts_by_source", "excluded_title_count", "eligible_counts_after_exclusion",
        "selected_source_ids", "selected_count", "question_type_counts", "context_setting", "license")
        if key in pinned}
    metadata.update({"selection_version": HISTORICAL_SELECTION_VERSION,
        "selection_rule": "Exact question IDs from the pinned original UA-003F selection manifest.",
        "selected_question_ids": ids, "historical_original_excluded_id_count": 324,
        "historical_original_title_overlap_count": 495,
        "selected_count": len(cases), "question_type_counts": dict(counts)})
    return metadata, cases


def select_fresh_hotpot_cases(path: Path, repository_root: Path, *, per_type: int = 150,
                              seed: str = REPLICATION_SELECTION_VERSION
                              ) -> tuple[dict[str, Any], list[EvaluationCase]]:
    """Select hash-ordered balanced rows after source-ID and title-overlap exclusion."""
    rows, digest = _read_pinned_hotpot(path)
    excluded_ids, excluded_titles, source_counts = prior_hotpot_exclusions(repository_root, rows)
    excluded_overlap_ids: set[str] = set()
    selected_source_ids: dict[str, list[str]] = {}
    selected_rows: list[Mapping[str, Any]] = []
    eligible_counts: dict[str, int] = {}
    for kind in ("bridge", "comparison"):
        eligible = []
        for row in rows:
            if row["type"] != kind or str(row["id"]) in excluded_ids:
                continue
            if _case_titles(row) & excluded_titles:
                excluded_overlap_ids.add(str(row["id"]))
                continue
            eligible.append(row)
        eligible_counts[kind] = len(eligible)
        eligible.sort(key=lambda row: (hashlib.sha256(
            f"{seed}|{row['id']}".encode()).hexdigest(), str(row["id"])))
        chosen = eligible[:per_type]
        if len(chosen) != per_type:
            raise ValueError(f"Only {len(chosen)} document-disjoint {kind} cases; requested {per_type}")
        selected_source_ids[kind] = [str(row["id"]) for row in chosen]
        selected_rows.extend(chosen)

    cases = [_evaluation_case_from_row(row,
        dataset_version=f"{PINNED_DATASET_REVISION}:{path.name}:{seed}") for row in selected_rows]
    metadata: dict[str, Any] = {
        "selection_version": seed, "source_sha256": digest, "dataset_revision": PINNED_DATASET_REVISION,
        "source_split": "HotpotQA distractor validation development split",
        "selection_rule": "Within type, exclude prior IDs and any shared normalized source-document title; take first hash-ordered IDs.",
        "selection_seed": seed, "excluded_prior_question_ids": sorted(excluded_ids),
        "excluded_title_overlap_question_ids": sorted(excluded_overlap_ids),
        "prior_question_counts_by_source": source_counts, "excluded_title_count": len(excluded_titles),
        "eligible_counts_after_exclusion": eligible_counts, "selected_source_ids": selected_source_ids,
        "selected_count": len(cases), "question_type_counts": {"bridge": per_type, "comparison": per_type},
        "context_setting": "retrieval only within each question's supplied distractor paragraphs",
        "license": "CC BY-SA 4.0",
    }
    return metadata, cases


def build_five_passage_primary_records(cases: Sequence[EvaluationCase]) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """Build expected evidence records in memory without touching destination files."""
    rows: list[dict[str, Any]] = []
    corpus_files: dict[str, bytes] = {}
    for case in cases:
        version = hashlib.sha256(json.dumps(case.documents, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        references = [EvidenceReference("configured_corpus", str(doc["id"]), "document", version, 0)
                      for doc in case.documents]
        retriever = BM25Retriever(references, case.documents, dataset_version=version, snapshot=0)
        results = retriever.retrieve(case.question, top_k=5)
        evidence: list[dict[str, Any]] = []
        for result in results:
            ref = result.reference
            evidence.append({"reference": {"source": ref.source, "record_key": ref.record_key,
                "field": ref.field, "dataset_version": ref.dataset_version, "snapshot": ref.snapshot,
                "as_of": ref.as_of, "lineage": list(ref.lineage)},
                "evidence_id": f"{ref.source}:{ref.record_key}:{ref.field}:snapshot:{ref.snapshot}",
                "content": str(result.record.get("text", "")), "retrieval_score": result.score,
                "acquired_in_round": 1, "model_visible_in_calls": [1]})
        support_set = set(case.annotated_supporting_evidence or ())
        acquired_ids = {str(item["reference"]["record_key"]) for item in evidence}
        rows.append({"question_id": case.case_id, "source_question_id": case.case_id,
            "partition": "replication", "case_type": case.category, "dataset_id": case.dataset_id,
            "dataset_version": case.dataset_version, "question": case.question,
            "assignment_status": "completed", "reference_answers": list(case.reference_answers or ()),
            "evaluation_labels": {"complete_support_acquired": bool(support_set) and support_set <= acquired_ids},
            "annotated_supporting_evidence": list(case.annotated_supporting_evidence or ()),
            "investigation_result": {"evidence": evidence}})
        corpus_files[f"{case.case_id}.json"] = (json.dumps({"documents": case.documents},
            ensure_ascii=False, sort_keys=True) + "\n").encode()
    return rows, corpus_files


def build_five_and_eight_passage_snapshots(
    cases: Sequence[EvaluationCase],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, bytes]]:
    """Build one deterministic top-eight ranking and split its first five/next three.

    This gives each question one question-specific distractor-corpus BM25 pass;
    the five-passage snapshot is the exact prefix of the expanded snapshot.
    """
    primary_rows: list[dict[str, Any]] = []
    expanded_by_question: dict[str, dict[str, Any]] = {}
    corpus_files: dict[str, bytes] = {}
    for case in cases:
        version = hashlib.sha256(json.dumps(case.documents, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()
        references = [EvidenceReference("configured_corpus", str(doc["id"]), "document", version, 0)
            for doc in case.documents]
        retriever = BM25Retriever(references, case.documents, dataset_version=version, snapshot=0)
        started = time.perf_counter()
        ranked = retriever.retrieve(case.question, top_k=8)
        elapsed = time.perf_counter() - started
        if len(ranked) < 5:
            raise ValueError(f"Question-specific distractor corpus has fewer than five passages: {case.case_id}")
        evidence: list[dict[str, Any]] = []
        for result in ranked:
            ref = result.reference
            title = str(ref.record_key).split("::sentence:", 1)[0]
            evidence.append({"reference": {"source": ref.source, "record_key": ref.record_key,
                "field": ref.field, "dataset_version": ref.dataset_version, "snapshot": ref.snapshot,
                "as_of": ref.as_of, "lineage": list(ref.lineage)},
                "evidence_id": f"{ref.source}:{ref.record_key}:{ref.field}:snapshot:{ref.snapshot}",
                "content": format_source_sentence(title, str(result.record.get("text", ""))),
                "retrieval_score": float(result.score),
                "acquired_in_round": 1, "model_visible_in_calls": [1]})
        initial, expanded = evidence[:5], evidence[:8]
        support = sorted(set(case.annotated_supporting_evidence or ()))
        initial_keys = {str(item["reference"]["record_key"]) for item in initial}
        primary_rows.append({"question_id": case.case_id, "source_question_id": case.case_id,
            "partition": "replication", "case_type": case.category, "dataset_id": case.dataset_id,
            "dataset_version": case.dataset_version, "question": case.question,
            "assignment_status": "completed", "reference_answers": list(case.reference_answers or ()),
            "evaluation_labels": {"complete_support_acquired": bool(support) and set(support) <= initial_keys},
            "annotated_supporting_evidence": support, "investigation_result": {"evidence": initial}})
        expanded_by_question[case.case_id] = {"question_id": case.case_id,
            "initial_evidence": initial, "expanded_evidence": expanded,
            "initial_evidence_sha256": hashlib.sha256(json.dumps(initial, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest(),
            "expanded_evidence_sha256": hashlib.sha256(json.dumps(expanded, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest(),
            "additional_evidence_ids": [str(item["reference"]["record_key"]) for item in expanded[5:]],
            "additional_retrieval_attempts": 1, "returned_passages": len(ranked),
            "unique_added_passages": len({str(item["reference"]["record_key"]) for item in expanded[5:]}),
            "retrieval_latency_seconds": elapsed, "retrieval_scores": [float(item["retrieval_score"]) for item in expanded]}
        corpus_files[f"{case.case_id}.json"] = (json.dumps({"documents": case.documents},
            ensure_ascii=False, sort_keys=True) + "\n").encode()
    return primary_rows, expanded_by_question, corpus_files


def prepare_replication_artifacts(output_dir: Path, selection_metadata: Mapping[str, Any],
                                  primary_rows: Sequence[Mapping[str, Any]], corpus_files: Mapping[str, bytes],
                                  execution_identity: Mapping[str, Any], *, resume: bool) -> dict[str, Any]:
    """Preflight every identity and saved byte before creating any destination artifact."""
    primary_path = output_dir / "primary.jsonl"
    corpus_dir = output_dir / "corpora"
    protocol_path = output_dir / "replication_protocol.json"
    run_manifest_path = output_dir / "manifest.json"
    expected_by_id = {str(row["question_id"]): row for row in primary_rows}
    expected_ids = list(expected_by_id)
    protocol = {**selection_metadata,
        "schema_version": "ua003f-replication-execution-v2",
        "selected_question_ids": expected_ids,
        "primary_ledger_sha256": hashlib.sha256("".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in primary_rows).encode()).hexdigest(),
        "corpus_sha256_by_question": {Path(name).stem: hashlib.sha256(content).hexdigest()
                                      for name, content in corpus_files.items()},
        "execution_identity_sha256": execution_identity.get("execution_identity_sha256"),
        "model": execution_identity.get("model"), "model_digest": execution_identity.get("model_digest"),
        "runtime_version": execution_identity.get("runtime_version"),
        "generation": execution_identity.get("generation"),
        "decomposition_prompt": execution_identity.get("decomposition_prompt"),
        "coverage_prompt": execution_identity.get("coverage_prompt")}

    existing_protocol: dict[str, Any] | None = None
    if protocol_path.exists():
        existing_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        # Selection manifests created before v2 do not carry the complete runtime identity.
        # Their pinned selected IDs and exclusion lists are still checked exactly.
        for key in ("source_sha256", "selection_seed", "excluded_prior_question_ids",
                    "excluded_title_overlap_question_ids", "selected_source_ids", "selected_count"):
            if existing_protocol.get(key) != selection_metadata.get(key):
                raise ValueError(f"Saved replication selection is incompatible: {key}")
    if run_manifest_path.exists():
        saved = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if not resume or saved.get("execution_identity_sha256") != execution_identity.get("execution_identity_sha256"):
            raise ValueError("Saved replication execution identity is incompatible; no artifacts changed")
    elif resume and (primary_path.exists() or (output_dir / "decomposition.jsonl").exists()
                     or (output_dir / "coverage.jsonl").exists()
                     or (corpus_dir.exists() and any(corpus_dir.iterdir()))):
        raise ValueError("Cannot resume existing replication records without their execution manifest")
    elif not resume and any(path.exists() for path in
            (primary_path, output_dir / "decomposition.jsonl", output_dir / "coverage.jsonl")):
        raise ValueError("Replication artifacts already exist; use --resume to preserve and continue them")

    existing_rows: dict[str, dict[str, Any]] = {}
    if primary_path.exists():
        for line_no, line in enumerate(primary_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line:
                continue
            record = json.loads(line)
            qid = str(record.get("question_id"))
            if qid in existing_rows or qid not in expected_by_id:
                raise ValueError(f"Saved primary ledger has duplicate or unexpected question at line {line_no}")
            if json.dumps(record, ensure_ascii=False, sort_keys=True) != json.dumps(
                    expected_by_id[qid], ensure_ascii=False, sort_keys=True):
                raise ValueError(f"Saved question/evidence identity differs for {qid}")
            existing_rows[qid] = record
    for name, content in corpus_files.items():
        destination = corpus_dir / name
        if destination.exists() and destination.read_bytes() != content:
            raise ValueError(f"Saved corpus content differs for {name}")
    if (not resume and (existing_protocol is not None or run_manifest_path.exists()
            or primary_path.exists() or any((corpus_dir / name).exists() for name in corpus_files))):
        raise ValueError("Replication output already exists; pass --resume to continue it")

    # All compatibility checks above are read-only. Only now may missing artifacts be written.
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for name, content in corpus_files.items():
        destination = corpus_dir / name
        if not destination.exists():
            destination.write_bytes(content)
    missing = [row for qid, row in expected_by_id.items() if qid not in existing_rows]
    if missing:
        mode = "a" if primary_path.exists() else "w"
        with primary_path.open(mode, encoding="utf-8") as handle:
            for row in missing:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    if existing_protocol is None:
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
    return {"protocol": protocol, "new_primary_assignments": len(missing),
            "preserved_primary_assignments": len(existing_rows)}


def make_five_passage_primary_ledger(cases: Sequence[EvaluationCase], output_dir: Path) -> tuple[Path, Path]:
    """Create label-separated primary rows from the same case-bound BM25 index."""
    rows, corpus_files = build_five_passage_primary_records(cases)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = output_dir / "corpora"
    corpus_dir.mkdir(exist_ok=True)
    primary_path = output_dir / "primary.jsonl"
    for name, content in corpus_files.items():
        (corpus_dir / name).write_bytes(content)
    primary_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                            encoding="utf-8")
    return primary_path, corpus_dir


def requirement_retrieval_pilot(primary_path: Path, decomposition_path: Path, coverage_path: Path,
                                corpus_dir: Path, output_path: Path, *,
                                budgets: Sequence[int] = (1, 3, 5), seed: int = 44004,
                                bootstrap_resamples: int = 5000) -> dict[str, Any]:
    """Run offline support acquisition policies from saved five-passage evidence."""
    primary_rows = [json.loads(line) for line in primary_path.read_text(encoding="utf-8").splitlines() if line]
    decompositions = {str(row["question_id"]): row for row in
                      (json.loads(line) for line in decomposition_path.read_text(encoding="utf-8").splitlines() if line)}
    coverages = {str(row["question_id"]): row for row in
                 (json.loads(line) for line in coverage_path.read_text(encoding="utf-8").splitlines() if line)}
    eligible: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    for row in primary_rows:
        qid = str(row["question_id"])
        drow, crow = decompositions.get(qid, {}), coverages.get(qid, {})
        if row.get("partition") != "development":
            continue
        if not drow.get("decomposition"):
            excluded["invalid_decomposition"] += 1
            continue
        if not crow.get("coverage"):
            excluded["invalid_coverage"] += 1
            continue
        states = [str(item.get("status")) for item in crow["coverage"]]
        if not any(state in {"unsupported", "partially_supported"} for state in states):
            excluded["no_unsupported_or_partial_requirement"] += 1
            continue
        evidence = row["investigation_result"].get("evidence", [])
        if len(evidence) != 5:
            excluded["initial_evidence_not_five"] += 1
            continue
        eligible.append({**row, "_decomposition": drow["decomposition"], "_coverage": crow["coverage"]})

    outcomes: list[dict[str, Any]] = []
    for row in eligible:
        qid = str(row["question_id"])
        corpus_file = corpus_dir / f"{hashlib.sha256(qid.encode()).hexdigest()[:20]}.json"
        if not corpus_file.is_file():
            corpus_file = corpus_dir / f"{qid}.json"
        corpus_payload = json.loads(corpus_file.read_text(encoding="utf-8"))
        documents = corpus_payload if isinstance(corpus_payload, list) else corpus_payload["documents"]
        version = str(row["investigation_result"]["evidence"][0]["reference"]["dataset_version"])
        references = [EvidenceReference("configured_corpus", str(doc["id"]), "document", version, 0)
                      for doc in documents]
        retriever = BM25Retriever(references, documents, dataset_version=version, snapshot=0)
        initial_items = row["investigation_result"]["evidence"]
        initial_ids = {str(item["reference"]["record_key"]) for item in initial_items}
        expected_initial = [result.reference.record_key for result in retriever.retrieve(str(row["question"]), top_k=5)]
        actual_initial = [str(item["reference"]["record_key"]) for item in initial_items]
        if expected_initial != actual_initial:
            raise ValueError(f"Saved initial evidence ranking changed for {qid}")
        support = set(str(item) for item in row.get("annotated_supporting_evidence", []))
        evidence_texts = [str(item.get("content", "")) for item in initial_items]
        generic_query = forced_follow_up_query(str(row["question"]), evidence_texts)
        requirements = row["_decomposition"].get("requirements", [])
        status_by_id = {str(item["requirement_id"]): str(item["status"]) for item in row["_coverage"]}
        eligible_requirements = [item for item in requirements if status_by_id.get(str(item["requirement_id"]))
                                 in {"unsupported", "partially_supported"}]
        case_outcomes: dict[str, Any] = {"question_id": qid, "case_type": row.get("case_type"),
            "question": row["question"], "initial_evidence_ids": actual_initial,
            "annotated_support_ids": sorted(support), "initial_support_recall":
                len(support & initial_ids) / len(support) if support else None,
            "initial_support_complete": bool(support) and support <= initial_ids,
            "eligible_requirement_ids": [str(item["requirement_id"]) for item in eligible_requirements],
            "generic_query": generic_query, "strategies": {}}
        for budget in budgets:
            if budget < 0:
                raise ValueError("passage budgets must be nonnegative")
            for strategy in ("no_additional", "larger_fixed", "generic_follow_up", "requirement_guided"):
                started = time.perf_counter()
                attempts: list[dict[str, Any]] = []
                selected: list[str] = []
                duplicate_count = 0
                inspected_count = 0
                if budget and strategy in {"larger_fixed", "generic_follow_up"}:
                    query = str(row["question"]) if strategy == "larger_fixed" else generic_query
                    response = retriever.search(query, top_k=5 + budget)
                    attempts.append({"query": query, "returned": response.returned_count,
                                     "outcome": response.outcome_code})
                    for result in response.results:
                        inspected_count += 1
                        doc_id = result.reference.record_key
                        if doc_id in initial_ids or doc_id in selected:
                            duplicate_count += 1
                            continue
                        selected.append(doc_id)
                        if len(selected) >= budget:
                            break
                elif budget and strategy == "requirement_guided":
                    ranked_by_requirement: list[tuple[str, list[str]]] = []
                    for requirement in eligible_requirements[:budget]:
                        query = str(requirement["information_need"])
                        response = retriever.search(query, top_k=5 + budget)
                        attempts.append({"requirement_id": requirement["requirement_id"],
                                         "query": query, "returned": response.returned_count,
                                         "outcome": response.outcome_code})
                        ranked_by_requirement.append((str(requirement["requirement_id"]),
                                                      [result.reference.record_key for result in response.results]))
                    offsets = [0 for _ in ranked_by_requirement]
                    while len(selected) < budget and ranked_by_requirement:
                        advanced = False
                        for list_index, (_, ranked_ids) in enumerate(ranked_by_requirement):
                            if offsets[list_index] >= len(ranked_ids):
                                continue
                            doc_id = ranked_ids[offsets[list_index]]
                            offsets[list_index] += 1
                            advanced = True
                            inspected_count += 1
                            if doc_id in initial_ids or doc_id in selected:
                                duplicate_count += 1
                                continue
                            selected.append(doc_id)
                            if len(selected) == budget:
                                break
                        if len(selected) >= budget or not advanced:
                            break
                acquired = initial_ids | set(selected)
                case_outcomes["strategies"][f"{strategy}:{budget}"] = {
                    "strategy": strategy, "additional_passage_budget": 0 if strategy == "no_additional" else budget,
                    "retrieval_attempts": len(attempts),
                    "attempt_limit": 0 if strategy == "no_additional" else budget,
                    "attempts": attempts, "candidate_passages_inspected": inspected_count,
                    "additional_unique_passages": len(selected), "additional_passage_ids": selected,
                    "duplicate_passages": duplicate_count,
                    "exhausted_or_shortfall": strategy != "no_additional" and len(selected) < budget,
                    "support_recall_acquired": len(support & acquired) / len(support) if support else None,
                    "additional_annotated_support_recovered": len(support & set(selected)),
                    "support_gain": len(support & set(selected)) / len(support) if support else None,
                    "complete_annotated_support_acquired": bool(support) and support <= acquired,
                    "newly_complete": bool(support) and not (support <= initial_ids) and support <= acquired,
                    "model_visible_support_recall": len(support & initial_ids) / len(support) if support else None,
                    "model_calls": 0, "visibility_status": "new evidence acquired offline; not presented to a model",
                    "retrieval_latency_seconds": time.perf_counter() - started}
        outcomes.append(case_outcomes)

    def group_key(row: Mapping[str, Any]) -> str:
        qid = str(row["question_id"])
        corpus_file = corpus_dir / f"{hashlib.sha256(qid.encode()).hexdigest()[:20]}.json"
        if not corpus_file.is_file():
            corpus_file = corpus_dir / f"{qid}.json"
        payload = json.loads(corpus_file.read_text(encoding="utf-8"))
        docs = payload if isinstance(payload, list) else payload["documents"]
        titles = sorted({normalized_document_title(item["id"]) for item in docs})
        return hashlib.sha256("|".join(titles).encode()).hexdigest()

    parent = list(range(len(outcomes)))
    title_first: dict[str, int] = {}
    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    corpus_titles: list[set[str]] = []
    for row in outcomes:
        qid = str(row["question_id"])
        corpus_file = corpus_dir / f"{hashlib.sha256(qid.encode()).hexdigest()[:20]}.json"
        if not corpus_file.is_file():
            corpus_file = corpus_dir / f"{qid}.json"
        payload = json.loads(corpus_file.read_text(encoding="utf-8"))
        docs = payload if isinstance(payload, list) else payload["documents"]
        corpus_titles.append({normalized_document_title(item["id"]) for item in docs})
    for i, titles in enumerate(corpus_titles):
        for title in titles:
            if title in title_first:
                union(i, title_first[title])
            else:
                title_first[title] = i
    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    grouped: dict[int, list[int]] = {}
    for i in range(len(outcomes)):
        grouped.setdefault(root(i), []).append(i)
    group_ids = list(grouped)
    rng = __import__("numpy").random.default_rng(seed)
    summary: dict[str, Any] = {"schema_version": "ua004a-retrieval-pilot-summary-v2",
        "experiment_version": "ua004a-retrieval-rules-v1",
        "population_total": len(primary_rows), "eligible_questions": len(eligible),
        "ineligible_reasons": dict(excluded), "gold_support_completeness_after_eligibility": {
            "complete": sum(bool(row["initial_support_complete"]) for row in outcomes),
            "incomplete": sum(not bool(row["initial_support_complete"]) for row in outcomes)},
        "budgets": list(budgets), "bootstrap_seed": seed, "bootstrap_resamples": bootstrap_resamples,
        "group_count": len(grouped), "strategies": {}}
    keys = [f"{strategy}:{budget}" for budget in budgets for strategy in
            ("no_additional", "larger_fixed", "generic_follow_up", "requirement_guided")]
    for key in keys:
        records = [row["strategies"][key] for row in outcomes]
        recalls = [item["support_recall_acquired"] for item in records if item["support_recall_acquired"] is not None]
        gains = [item["support_gain"] for item in records if item["support_gain"] is not None]
        summary["strategies"][key] = {"n": len(records), "mean_final_support_recall":
            sum(recalls) / len(recalls) if recalls else None, "mean_support_gain":
            sum(gains) / len(gains) if gains else None,
            "cases_with_positive_gain": sum((item["support_gain"] or 0) > 0 for item in records),
            "newly_complete_cases": sum(item["newly_complete"] for item in records),
            "mean_unique_added": sum(item["additional_unique_passages"] for item in records) / len(records),
            "total_annotated_support_passages_recovered": sum(
                item["additional_annotated_support_recovered"] for item in records),
            "support_passages_per_unique_added_passage": (
                sum(item["additional_annotated_support_recovered"] for item in records) /
                sum(item["additional_unique_passages"] for item in records)
                if sum(item["additional_unique_passages"] for item in records) else None),
            "support_passages_per_retrieval_attempt": (
                sum(item["additional_annotated_support_recovered"] for item in records) /
                sum(item["retrieval_attempts"] for item in records)
                if sum(item["retrieval_attempts"] for item in records) else None),
            "total_duplicates": sum(item["duplicate_passages"] for item in records),
            "total_attempts": sum(item["retrieval_attempts"] for item in records),
            "mean_latency_seconds": sum(item["retrieval_latency_seconds"] for item in records) / len(records)}
    search_outcomes: Counter[str] = Counter(
        str(attempt.get("outcome", "unavailable")) for row in outcomes
        for strategy in row["strategies"].values() for attempt in strategy["attempts"])
    summary["retrieval_outcome_counts"] = dict(search_outcomes)
    paired: dict[str, Any] = {}
    for budget in budgets:
        left_key, right_key = f"requirement_guided:{budget}", f"larger_fixed:{budget}"
        diffs = [row["strategies"][left_key]["support_recall_acquired"] -
                 row["strategies"][right_key]["support_recall_acquired"] for row in outcomes]
        draws: list[float] = []
        for _ in range(bootstrap_resamples):
            sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
            indices = [idx for group in sampled for idx in grouped[int(group)]]
            draws.append(sum(diffs[index] for index in indices) / len(indices))
        ordered = sorted(draws)
        paired[str(budget)] = {"comparison": "requirement_guided_minus_larger_fixed",
            "n_paired": len(diffs), "mean_difference": sum(diffs) / len(diffs),
            "group_count": len(grouped), "valid_resamples": len(draws),
            "ci95": [ordered[int(.025 * (len(ordered) - 1))], ordered[int(.975 * (len(ordered) - 1))]]}
    summary["paired_primary"] = paired
    stratified: dict[str, Any] = {}
    strata: dict[str, list[dict[str, Any]]] = {"bridge": [], "comparison": [],
        "initial_support_complete": [], "initial_support_incomplete": []}
    for row in outcomes:
        strata[str(row["case_type"]).split("/", 1)[0]].append(row)
        strata["initial_support_complete" if row["initial_support_complete"]
               else "initial_support_incomplete"].append(row)
    for name, subset in strata.items():
        stratified[name] = {"n": len(subset), "strategies": {}}
        for key in keys:
            local = [row["strategies"][key] for row in subset]
            valid = [item["support_recall_acquired"] for item in local
                     if item["support_recall_acquired"] is not None]
            stratified[name]["strategies"][key] = {
                "mean_final_support_recall": sum(valid) / len(valid) if valid else None,
                "positive_support_gain_cases": sum((item["support_gain"] or 0.0) > 0 for item in local),
                "newly_complete_cases": sum(bool(item["newly_complete"]) for item in local),
                "mean_unique_added": sum(item["additional_unique_passages"] for item in local) / len(local)
                    if local else None}
    summary["stratified"] = stratified
    summary["per_question"] = outcomes
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return summary


def _retrieval_features(question: str, evidence: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    texts = [str(item.get("content", "")) for item in evidence]
    scores = [float(item["retrieval_score"]) for item in evidence
              if isinstance(item.get("retrieval_score"), (int, float))]
    terms, evidence_terms = set(_word_tokens(question)), set(_word_tokens(" ".join(texts)))
    references = [item.get("reference", {}) for item in evidence]
    titles = [normalized_document_title(ref.get("record_key", "")) for ref in references]
    counts = Counter(titles)
    ordered = sorted(scores, reverse=True)
    overlaps: list[float] = []
    token_sets = [set(_word_tokens(text)) for text in texts]
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = token_sets[i] | token_sets[j]
            if union:
                overlaps.append(len(token_sets[i] & token_sets[j]) / len(union))
    return {
        "unique_source_document_count": float(len(counts)) if counts else None,
        "bm25_top_score": max(scores) if scores else None,
        "bm25_mean_score": float(np.mean(scores)) if scores else None,
        "bm25_score_std": float(np.std(scores)) if scores else None,
        "bm25_top_two_margin": ordered[0] - ordered[1] if len(ordered) >= 2 else None,
        "bm25_relative_decay": (ordered[0] - ordered[-1]) / ordered[0]
            if len(ordered) >= 2 and ordered[0] else None,
        "question_term_coverage": len(terms & evidence_terms) / len(terms) if terms else None,
        "query_evidence_lexical_overlap": _overlap(question, " ".join(texts)),
        "mean_evidence_word_count": float(np.mean([len(_word_tokens(text)) for text in texts])) if texts else None,
        "evidence_redundancy_jaccard": float(np.mean(overlaps)) if overlaps else None,
        "source_document_concentration": max(counts.values()) / len(references) if references else None,
    }


def _overlap_groups(rows: Sequence[Mapping[str, Any]], corpus_dir: Path) -> np.ndarray:
    parents = list(range(len(rows)))
    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parents[rb] = ra
    first: dict[str, int] = {}
    for index, row in enumerate(rows):
        qid = str(row["question_id"])
        path = corpus_dir / f"{qid}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        docs = payload if isinstance(payload, list) else payload["documents"]
        for doc in docs:
            title = normalized_document_title(doc["id"])
            if title in first:
                union(index, first[title])
            else:
                first[title] = index
    return np.asarray([find(i) for i in range(len(rows))])


def _calibration_intercept(probabilities: np.ndarray, prevalence: float) -> float:
    """Solve the fixed-slope calibration intercept by bounded bisection."""
    clipped = np.clip(probabilities, 1e-8, 1 - 1e-8)
    logits = np.log(clipped / (1.0 - clipped))
    low, high = -30.0, 30.0
    for _ in range(100):
        middle = (low + high) / 2.0
        mean = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(logits + middle, -40, 40)))))
        if mean < prevalence:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def tie_preserving_reliability_bins(y: Sequence[int] | np.ndarray,
                                   probabilities: Sequence[float] | np.ndarray, *,
                                   max_bins: int = 10) -> tuple[str, list[dict[str, Any]]]:
    """Group equal predictions together; a constant predictor yields one point."""
    target = np.asarray(y, dtype=int)
    values = np.asarray(probabilities, dtype=float)
    if target.ndim != 1 or values.ndim != 1 or len(target) != len(values) or not len(target):
        raise ValueError("reliability inputs must be nonempty one-dimensional arrays of equal length")
    distinct = np.unique(values)
    if len(distinct) <= max_bins:
        groups = [np.flatnonzero(values == value) for value in distinct]
        description = "one group per distinct prediction; ties preserved"
    else:
        chunks = np.array_split(distinct, max_bins)
        groups = [np.flatnonzero(np.isin(values, chunk)) for chunk in chunks if len(chunk)]
        description = f"up to {max_bins} ordered bins over distinct prediction values; ties preserved"
    return description, [{"n": int(len(indexes)),
        "distinct_prediction_count": int(len(np.unique(values[indexes]))),
        "mean_prediction": float(np.mean(values[indexes])),
        "observed_prevalence": float(np.mean(target[indexes]))}
        for indexes in groups if len(indexes)]


def score_fresh_support_replication(observations_path: Path, development_features_path: Path,
                                    replication_features_path: Path, replication_primary_path: Path,
                                    replication_corpus_dir: Path, output_path: Path, *,
                                    bootstrap_seed: int = 44003, bootstrap_resamples: int = 5000
                                    ) -> dict[str, Any]:
    """Fit fixed models on 138 development cases and score fresh cases without tuning."""
    observations = json.loads(observations_path.read_text(encoding="utf-8"))["observations"]
    dev = [row for row in observations if row.get("partition") == "development"]
    if len(dev) != 138:
        raise ValueError(f"Expected 138 development cases, found {len(dev)}")
    dev_by = {str(row["question_id"]): row for row in dev}
    dev_features = {str(row["question_id"]): row["feature"] for row in
                    (json.loads(line) for line in development_features_path.read_text(encoding="utf-8").splitlines() if line)}
    train_ids = [str(row["question_id"]) for row in dev]
    development_training_bytes = json.dumps(dev, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()
    y_train = np.asarray([int(bool(row["evidence_support"]["complete_support_visible"])) for row in dev])
    if int(y_train.sum()) != 57:
        raise ValueError(f"Expected 57 positive development labels, found {int(y_train.sum())}")
    primary_rows = [json.loads(line) for line in replication_primary_path.read_text(encoding="utf-8").splitlines() if line]
    feature_rows = [json.loads(line) for line in replication_features_path.read_text(encoding="utf-8").splitlines() if line]
    if any(row.get("decomposition_status") == "not_run" or
           (row.get("decomposition_status") == "validated" and row.get("coverage_status") == "not_run")
           for row in feature_rows):
        raise ValueError("Replication acquisition is incomplete; score only after every planned call has an outcome")
    features = {str(row["question_id"]): row["feature"] for row in feature_rows}
    feature_records = {str(row["question_id"]): row for row in feature_rows}
    if len(primary_rows) != 300 or len(features) != 300:
        raise ValueError("Fresh replication must contain exactly 300 primary cases and feature rows")
    targets: list[int] = []
    support_recall_targets: list[float] = []
    categories: list[str] = []
    replication_rows: list[dict[str, Any]] = []
    retrieval_values: dict[str, dict[str, float | None]] = {}
    for row in primary_rows:
        support = set(str(value) for value in row.get("annotated_supporting_evidence", []))
        evidence = row["investigation_result"].get("evidence", [])
        visible = {str(item["reference"]["record_key"]) for item in evidence}
        if not support:
            raise ValueError("HotpotQA replication support label is unavailable; refusing fabricated target")
        targets.append(int(support <= visible))
        support_recall_targets.append(len(support & visible) / len(support))
        categories.append(str(row.get("case_type", "")).split("/", 1)[0])
        replication_rows.append(row)
        retrieval_values[str(row["question_id"])] = _retrieval_features(str(row["question"]), evidence)
    y = np.asarray(targets, dtype=int)
    qids = [str(row["question_id"]) for row in replication_rows]
    train_retrieval = [dev_by[qid]["inference_features"]["A_retrieval_only"] for qid in train_ids]
    dev_simple = [dev_features[qid] for qid in train_ids]
    rep_simple = [features[qid] for qid in qids]
    retrieval_names = tuple(name for name in sorted(train_retrieval[0]) if name != "retrieved_passage_count")
    count_names = ("requirement_count",)
    lexical_names = ("requirement_count", "lexical_minimum", "lexical_mean", "lexical_dispersion")
    coverage_names = ("supported_fraction", "partially_supported_fraction", "unsupported_fraction", "unclear_fraction")
    all_names = ("requirement_count", *coverage_names, "lexical_minimum", "lexical_mean", "lexical_dispersion")

    def number(value: object) -> float:
        if isinstance(value, bool):
            return float(value)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) else float("nan")
    def matrices(source: str, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        def values(item: Mapping[str, Any], name: str) -> object:
            if source == "retrieval":
                return item.get(name)
            return item.get(name)
        train_rows: list[list[float]] = []
        test_rows: list[list[float]] = []
        for item in (train_retrieval if source == "retrieval" else dev_simple):
            train_rows.append([number(values(item, name)) for name in names])
        rep_source: Sequence[Mapping[str, Any]] = ([retrieval_values[qid] for qid in qids]
            if source == "retrieval" else rep_simple)
        for item in rep_source:
            test_rows.append([number(values(item, name)) for name in names])
        return np.asarray(train_rows, dtype=float), np.asarray(test_rows, dtype=float)

    config: dict[str, tuple[str, tuple[str, ...]]] = {
        "acquisition_success_only": ("simple", ("decomposition_available", "coverage_available")),
        "retrieval_only": ("retrieval", retrieval_names),
        "requirement_count": ("simple", count_names),
        "lexical_coverage_plus_count": ("simple", lexical_names),
        "model_coverage": ("simple", coverage_names),
        "supported_fraction_primary": ("simple", ("supported_fraction",)),
        "all_simplified_secondary": ("simple", all_names),
    }
    predictions: dict[str, np.ndarray] = {"constant_development_prevalence":
                                          np.full(len(y), float(y_train.mean()))}
    coefficients: dict[str, Any] = {}
    for name, (source, names) in config.items():
        train_x, test_x = matrices(source, names)
        estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=37))
        estimator.fit(train_x, y_train)
        predictions[name] = estimator.predict_proba(test_x)[:, 1]
        logistic = estimator.steps[-1][1]
        coefficients[name] = {"features": list(names),
            "standardized_coefficients": [float(value) for value in logistic.coef_[0]],
            "intercept": float(logistic.intercept_[0])}
    # Prespecified missingness sensitivity: refit only on development, once, without imputer indicators.
    no_indicator_predictions: dict[str, np.ndarray] = {}
    for name in ("supported_fraction_primary", "all_simplified_secondary"):
        source, names = config[name]
        train_x, test_x = matrices(source, names)
        estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
            StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=37))
        estimator.fit(train_x, y_train)
        no_indicator_predictions[name] = estimator.predict_proba(test_x)[:, 1]
    groups = _overlap_groups(replication_rows, replication_corpus_dir)
    group_values = sorted(set(groups.tolist()))
    group_indices = {group: np.flatnonzero(groups == group) for group in group_values}
    rng = np.random.default_rng(bootstrap_seed)
    paired: dict[str, Any] = {}
    for left, right in (("supported_fraction_primary", "retrieval_only"),
                        ("supported_fraction_primary", "constant_development_prevalence"),
                        ("all_simplified_secondary", "retrieval_only"),
                        ("all_simplified_secondary", "supported_fraction_primary")):
        draws: dict[str, list[float]] = {metric: [] for metric in ("auroc", "average_precision", "brier_score", "log_loss")}
        for _ in range(bootstrap_resamples):
            sampled = rng.choice(group_values, size=len(group_values), replace=True)
            indices = np.concatenate([group_indices[int(group)] for group in sampled])
            if len(np.unique(y[indices])) < 2:
                continue
            a, b = _binary_metrics(y[indices], predictions[left][indices]), _binary_metrics(y[indices], predictions[right][indices])
            for metric in draws:
                draws[metric].append(a[metric] - b[metric])
        paired[f"{left}-minus-{right}"] = {"n_paired": len(y), "group_count": len(group_values),
            "valid_resamples": len(draws["auroc"]), "metrics": {
                metric: {"difference": _binary_metrics(y, predictions[left])[metric] -
                          _binary_metrics(y, predictions[right])[metric],
                         "ci95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))]}
                for metric, values in draws.items()}}
    metrics: dict[str, Any] = {}
    metric_draws: dict[str, dict[str, list[float]]] = {name: {metric: [] for metric in
        ("auroc", "average_precision", "brier_score", "log_loss")} for name in predictions}
    rng_ci = np.random.default_rng(bootstrap_seed + 1)
    for _ in range(bootstrap_resamples):
        sampled_groups = rng_ci.choice(group_values, size=len(group_values), replace=True)
        indexes = np.concatenate([group_indices[int(group)] for group in sampled_groups])
        if len(np.unique(y[indexes])) < 2:
            continue
        for name, probability in predictions.items():
            values = _binary_metrics(y[indexes], probability[indexes])
            for metric, value in values.items():
                metric_draws[name][metric].append(value)
    for name, probability in predictions.items():
        intercept = _calibration_intercept(probability, float(y.mean()))
        binning, bins = tie_preserving_reliability_bins(y, probability)
        metrics[name] = {"n": len(y), "positive_count": int(y.sum()), "prevalence": float(y.mean()),
            **_binary_metrics(y, probability), "calibration_in_the_large_intercept": float(intercept),
            "group_bootstrap_ci95": {metric: [float(np.quantile(values, .025)),
                float(np.quantile(values, .975))] for metric, values in metric_draws[name].items()},
            "group_bootstrap_valid_resamples": len(metric_draws[name]["auroc"]),
            "prediction_quantiles": {str(q): float(np.quantile(probability, q))
                for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
            "mean_prediction": float(probability.mean()), "reliability_binning": binning,
            "reliability_bins": bins}
    by_type: dict[str, Any] = {}
    for kind in ("bridge", "comparison"):
        mask = np.asarray([value == kind for value in categories])
        local_y = y[mask]
        by_type[kind] = {"n": int(mask.sum()), "positive_count": int(local_y.sum()),
            "prevalence": float(local_y.mean()), "acquisition_decompositions_valid":
                sum(features[qid].get("decomposition_available") is True for qid, flag in zip(qids, mask, strict=True) if flag),
            "coverage_valid": sum(features[qid].get("coverage_available") is True for qid, flag in zip(qids, mask, strict=True) if flag),
            "decomposition_status_counts": dict(Counter(str(feature_records[qid].get("decomposition_status", "unavailable"))
                for qid, flag in zip(qids, mask, strict=True) if flag)),
            "coverage_status_counts": dict(Counter(str(feature_records[qid].get("coverage_status", "unavailable"))
                for qid, flag in zip(qids, mask, strict=True) if flag)),
            "fully_supported_assessments": sum(features[qid].get("supported_fraction") == 1.0
                for qid, flag in zip(qids, mask, strict=True) if flag),
            "fully_supported_but_annotated_support_incomplete": sum(
                features[qid].get("supported_fraction") == 1.0 and not bool(y[index])
                for index, (qid, flag) in enumerate(zip(qids, mask, strict=True)) if flag),
            "mean_requirement_count": float(np.mean([features[qid]["requirement_count"] for qid, flag
                in zip(qids, mask, strict=True) if flag and features[qid].get("requirement_count") is not None]))
                if any(flag and features[qid].get("requirement_count") is not None
                       for qid, flag in zip(qids, mask, strict=True)) else None,
            "models": {name: (_binary_metrics(local_y, probability[mask]) if len(np.unique(local_y)) == 2 else None)
                       for name, probability in predictions.items()}}
    recall_values = np.asarray(support_recall_targets, dtype=float)
    supported_probability = predictions["supported_fraction_primary"]
    corr = float(np.corrcoef(recall_values, supported_probability)[0, 1]) \
        if np.std(recall_values) > 0 and np.std(supported_probability) > 0 else None
    output = {"schema_version": "ua003f-fixed-development-models-replication-v1",
        "training_population": {"dataset": "UA-003A HotpotQA distractor validation development",
            "n": len(y_train), "positive_count": int(y_train.sum()), "training_only": True,
            "models_fit_once_on_development": True,
            "development_observations_sha256": hashlib.sha256(development_training_bytes).hexdigest(),
            "development_features_sha256": hashlib.sha256(development_features_path.read_bytes()).hexdigest()},
        "evaluation_population": {"n": len(y), "positive_count": int(y.sum()),
            "dataset": "fresh document-disjoint HotpotQA distractor validation development questions",
            "negative_count": int(len(y) - y.sum()),
            "valid_decompositions": sum(features[qid].get("decomposition_available") is True for qid in qids),
            "valid_coverage_assessments": sum(features[qid].get("coverage_available") is True for qid in qids),
            "calibration_mapping_fit": False, "test_partition_used": False},
        "feature_configurations": {name: {"source": source, "features": list(names)}
                                   for name, (source, names) in config.items()},
        "models": metrics, "paired_group_bootstrap": paired, "question_type": by_type,
        "secondary_annotated_support_fraction": {"mean": float(recall_values.mean()),
            "median": float(np.median(recall_values)),
            "complete_support_count": int(y.sum()), "correlation_with_supported_fraction_score": corr,
            "interpretation": "descriptive reference-support recall, not semantic sufficiency"},
        "coefficients": coefficients, "groups": {"count": len(group_values),
            "procedure": "resample source-document-overlap groups with replacement; paired model predictions"},
        "prediction_rows": [{"question_id": qid, "target": int(y[i]), "case_type": categories[i],
            "source_group": int(groups[i]),
            **{name: float(values[i]) for name, values in predictions.items()}}
            for i, qid in enumerate(qids)]}
    valid_coverage = np.asarray([features[qid].get("coverage_available") is True for qid in qids], dtype=bool)
    complete_case_metrics = {name: {"n": int(valid_coverage.sum()),
        "positive_count": int(y[valid_coverage].sum()),
        **_binary_metrics(y[valid_coverage], predictions[name][valid_coverage])}
        for name in ("supported_fraction_primary", "all_simplified_secondary")}
    no_indicator_metrics = {name: {"n": len(y), "positive_count": int(y.sum()),
        **_binary_metrics(y, probability)} for name, probability in no_indicator_predictions.items()}
    dev_feature_matrix = np.asarray([[number(dev_features[qid].get("supported_fraction"))]
                                     for qid in train_ids], dtype=float)
    dev_supported_model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
        keep_empty_features=True), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=37))
    dev_supported_model.fit(dev_feature_matrix, y_train)
    fitted_dev_probability = dev_supported_model.predict_proba(dev_feature_matrix)[:, 1]
    dev_missing = np.asarray([dev_features[qid].get("coverage_available") is not True for qid in train_ids], dtype=bool)
    dev_full = np.asarray([dev_features[qid].get("supported_fraction") == 1.0 for qid in train_ids], dtype=bool)
    output["missingness_sensitivity"] = {
        "replication_coverage_missing": int((~valid_coverage).sum()),
        "replication_missing_cases_complete_support": int(y[~valid_coverage].sum()),
        "development_coverage_missing": int(dev_missing.sum()),
        "development_missing_cases_complete_support": int(y_train[dev_missing].sum()),
        "development_in_sample_mean_probability_missing": float(fitted_dev_probability[dev_missing].mean()),
        "development_in_sample_mean_probability_fully_supported": float(fitted_dev_probability[dev_full].mean()),
        "complete_case_subsets_of_planned_fixed_predictions": complete_case_metrics,
        "refit_without_imputer_generated_indicators": no_indicator_metrics,
        "imputation_note": "Planned models omit explicit acquisition-success features but SimpleImputer(add_indicator=True) encodes implicit missingness; the no-indicator sensitivity uses add_indicator=False. Complete-case values subset the fixed planned predictions and do not refit on the evaluation population."}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return output


def replication_overlap_sensitivity(scores_path: Path, output_path: Path, *,
        directly_exposed: str = "5ac2ed41554299218029db96",
        title_overlap: str = "5a872c3f5542994775f607a8",
        bootstrap_seed: int = 44117, bootstrap_resamples: int = 5000) -> dict[str, Any]:
    """Re-score fixed predictions after disclosed exposure exclusions; never refit."""
    rows = json.loads(scores_path.read_text(encoding="utf-8"))["prediction_rows"]
    specs = {"planned_300": set(), "exclude_direct_exposure": {directly_exposed},
        "exclude_both_exposure_cases": {directly_exposed, title_overlap}}
    models = ("supported_fraction_primary", "retrieval_only", "all_simplified_secondary")
    output: dict[str, Any] = {"schema_version": "ua003f-overlap-sensitivity-v1",
        "method": "offline rescoring of fixed development-fitted probabilities; no refitting or inference",
        "directly_exposed_question_id": directly_exposed, "additional_title_overlap_question_id": title_overlap,
        "bootstrap_seed": bootstrap_seed, "bootstrap_resamples": bootstrap_resamples, "populations": {}}
    for population, excluded in specs.items():
        kept = [row for row in rows if str(row["question_id"]) not in excluded]
        y = np.asarray([int(row["target"]) for row in kept])
        groups: dict[int, list[int]] = {}
        for index, row in enumerate(kept):
            groups.setdefault(int(row["source_group"]), []).append(index)
        group_ids = list(groups)
        rng = np.random.default_rng(bootstrap_seed)
        metrics: dict[str, Any] = {}
        arrays = {name: np.asarray([float(row[name]) for row in kept]) for name in models}
        for name, probability in arrays.items():
            draws: dict[str, list[float]] = {key: [] for key in ("auroc", "average_precision", "brier_score", "log_loss")}
            for _ in range(bootstrap_resamples):
                sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
                indexes = np.concatenate([np.asarray(groups[int(group)], dtype=int) for group in sampled])
                if len(np.unique(y[indexes])) < 2:
                    continue
                values = _binary_metrics(y[indexes], probability[indexes])
                for metric in draws:
                    draws[metric].append(float(values[metric]))
            metrics[name] = {"n": len(kept), "positive_count": int(y.sum()),
                "prevalence": float(y.mean()), **_binary_metrics(y, probability),
                "group_bootstrap_ci95": {metric: [float(np.quantile(values, .025)),
                    float(np.quantile(values, .975))] for metric, values in draws.items()},
                "valid_resamples": len(draws["auroc"])}
        output["populations"][population] = {"excluded_question_ids": sorted(excluded),
            "n": len(kept), "group_count": len(group_ids), "models": metrics,
            "supported_fraction_minus_retrieval_auroc":
                metrics["supported_fraction_primary"]["auroc"] - metrics["retrieval_only"]["auroc"]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return output


def export_replication_review(primary_path: Path, decomposition_path: Path, coverage_path: Path,
                              scores_path: Path, output_dir: Path, *, seed: str = "ua003f-review-v1",
                              per_type_per_tail: int = 10) -> dict[str, Any]:
    """Write blinded staged assessment files and a separate local mapping key."""
    primary = {str(row["question_id"]): row for row in
               (json.loads(line) for line in primary_path.read_text(encoding="utf-8").splitlines() if line)}
    decompositions = {str(row["question_id"]): row for row in
                      (json.loads(line) for line in decomposition_path.read_text(encoding="utf-8").splitlines() if line)}
    coverages = {str(row["question_id"]): row for row in
                 (json.loads(line) for line in coverage_path.read_text(encoding="utf-8").splitlines() if line)}
    score_rows = json.loads(scores_path.read_text(encoding="utf-8"))["prediction_rows"]
    candidates: dict[str, list[tuple[float, str]]] = {"bridge": [], "comparison": []}
    for score in score_rows:
        qid = str(score["question_id"])
        if qid not in primary or not decompositions.get(qid, {}).get("decomposition") or not coverages.get(qid, {}).get("coverage"):
            continue
        category = str(score.get("case_type", "")).split("/", 1)[0]
        if category in candidates:
            candidates[category].append((float(score["supported_fraction_primary"]), qid))
    selected: list[tuple[float, str]] = []
    for category, values in candidates.items():
        ordered = sorted(values, key=lambda item: (item[0], item[1]))
        if len(ordered) < 2 * per_type_per_tail:
            raise ValueError(f"Not enough valid {category} records for the blinded review sample")
        selected.extend(ordered[:per_type_per_tail])
        selected.extend(ordered[-per_type_per_tail:])
    selected.sort(key=lambda item: hashlib.sha256(f"{seed}|{item[1]}".encode()).hexdigest())
    stage1: list[dict[str, Any]] = []
    stage2: list[dict[str, Any]] = []
    stage3: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    for index, (_, qid) in enumerate(selected, 1):
        review_id = f"review-{index:03d}"
        mapping[review_id] = qid
        question = str(primary[qid]["question"])
        requirements = decompositions[qid]["decomposition"]["requirements"]
        evidence = primary[qid]["investigation_result"].get("evidence", [])
        evidence_by_id = {str(item["evidence_id"]): item for item in evidence}
        stage1.append({"review_id": review_id, "question": question,
            "requirements": [item["information_need"] for item in requirements],
            "requirement_relevance": None, "requirements_complete": None, "hop_separation": None,
            "redundancy": None, "unsupported_assumptions": None, "explanation": None})
        stage2.append({"review_id": review_id, "question": question,
            "requirements": requirements,
            "visible_evidence": [{"evidence_id": item["evidence_id"], "text": item["content"]} for item in evidence],
            "independent_requirement_support": [{"requirement_id": item["requirement_id"],
                "status": None, "evidence_ids": [], "explanation": None} for item in requirements],
            "semantic_answerability": None, "explanation": None})
        cited_ids = {str(evidence_id) for assessment in coverages[qid]["coverage"]
                     for evidence_id in assessment.get("evidence_ids", [])}
        stage3.append({"review_id": review_id, "model_requirement_coverage": coverages[qid]["coverage"],
            "model_cited_evidence": [{"evidence_id": evidence_id,
                "text": evidence_by_id[evidence_id]["content"]} for evidence_id in sorted(cited_ids)
                if evidence_id in evidence_by_id],
            "reference_support_ids": primary[qid].get("annotated_supporting_evidence"),
            "discrepancy_explanation": None})
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("stage1_requirements.jsonl", stage1), ("stage2_evidence.jsonl", stage2),
                       ("stage3_comparison.jsonl", stage3)):
        (output_dir / name).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                                        for row in rows), encoding="utf-8")
    (output_dir / "mapping_key.json").write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    manifest = {"schema_version": "ua003f-staged-review-v1", "seed": seed,
        "selection_rule": f"within bridge and comparison, take {per_type_per_tail} lowest and {per_type_per_tail} highest fixed supported-fraction predictions; hash-shuffle records",
        "record_count": len(selected), "counts_by_type": {key: len(value) for key, value in candidates.items()},
        "human_ratings_filled": False, "stage1_hides": ["evidence", "model coverage", "gold support", "predictions"],
        "stage2_hides": ["model coverage", "gold support", "predictions"],
        "stage3_contains": ["model coverage", "gold support"], "files": [
            "stage1_requirements.jsonl", "stage2_evidence.jsonl", "stage3_comparison.jsonl", "mapping_key.json"]}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def export_discrepancy_review(primary_path: Path, decomposition_path: Path, coverage_path: Path,
                              features_path: Path, scores_path: Path, original_mapping_path: Path,
                              output_dir: Path, *,
                              seed: str = "ua003f-discrepancy-review-v1", per_type: int = 10) -> dict[str, Any]:
    """Export a separate discrepancy-enriched sample; does not alter the original packet."""
    primary = {str(row["question_id"]): row for row in
        (json.loads(line) for line in primary_path.read_text(encoding="utf-8").splitlines() if line)}
    decompositions = {str(row["question_id"]): row for row in
        (json.loads(line) for line in decomposition_path.read_text(encoding="utf-8").splitlines() if line)}
    coverages = {str(row["question_id"]): row for row in
        (json.loads(line) for line in coverage_path.read_text(encoding="utf-8").splitlines() if line)}
    features = {str(row["question_id"]): row["feature"] for row in
        (json.loads(line) for line in features_path.read_text(encoding="utf-8").splitlines() if line)}
    already_reviewed = set(json.loads(original_mapping_path.read_text(encoding="utf-8")).values())
    predictions = json.loads(scores_path.read_text(encoding="utf-8"))["prediction_rows"]
    by_type: dict[str, list[str]] = {"bridge": [], "comparison": []}
    for row in predictions:
        qid = str(row["question_id"])
        if (int(row["target"]) == 0 and qid not in already_reviewed and
                features.get(qid, {}).get("supported_fraction") == 1.0 and
                decompositions.get(qid, {}).get("decomposition") and coverages.get(qid, {}).get("coverage")):
            kind = str(row.get("case_type", "")).split("/", 1)[0]
            if kind in by_type:
                by_type[kind].append(qid)
    selected: list[str] = []
    for kind in ("bridge", "comparison"):
        ordered = sorted(by_type[kind], key=lambda qid: hashlib.sha256(f"{seed}|{qid}".encode()).hexdigest())
        selected.extend(ordered[:per_type])
    if not selected:
        raise ValueError("No discrepancy cases remain outside the original review packet")
    stage1: list[dict[str, Any]] = []
    stage2: list[dict[str, Any]] = []
    stage3: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    for index, qid in enumerate(selected, 1):
        review_id = f"discrepancy-{index:03d}"
        mapping[review_id] = qid
        question = str(primary[qid]["question"])
        requirements = decompositions[qid]["decomposition"]["requirements"]
        evidence = primary[qid]["investigation_result"].get("evidence", [])
        evidence_by_id = {str(item["evidence_id"]): item for item in evidence}
        stage1.append({"review_id": review_id, "question": question,
            "requirements": [item["information_need"] for item in requirements],
            "requirement_relevance": None, "requirements_complete": None, "hop_separation": None,
            "redundancy": None, "unsupported_assumptions": None, "explanation": None})
        stage2.append({"review_id": review_id, "question": question, "requirements": requirements,
            "visible_evidence": [{"evidence_id": item["evidence_id"], "text": item["content"]} for item in evidence],
            "independent_requirement_support": [{"requirement_id": item["requirement_id"],
                "status": None, "evidence_ids": [], "explanation": None} for item in requirements],
            "semantic_answerability": None, "explanation": None})
        cited = {str(eid) for item in coverages[qid]["coverage"] for eid in item.get("evidence_ids", [])}
        stage3.append({"review_id": review_id, "model_requirement_coverage": coverages[qid]["coverage"],
            "model_cited_evidence": [{"evidence_id": eid, "text": evidence_by_id[eid]["content"]}
                                      for eid in sorted(cited) if eid in evidence_by_id],
            "reference_support_ids": primary[qid].get("annotated_supporting_evidence"),
            "discrepancy_explanation": None})
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("stage1_requirements.jsonl", stage1), ("stage2_evidence.jsonl", stage2),
                       ("stage3_comparison.jsonl", stage3)):
        (output_dir / name).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows), encoding="utf-8")
    (output_dir / "mapping_key.json").write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    guide = """# UA-003F discrepancy review guide\n\nThis is a targeted sample of cases whose model assessment marked every requirement supported while annotated positive support was incomplete. It is not representative. Leave ratings blank until reviewed.\n\nStage 1: assess requirement relevance (does each requirement address the question?), completeness (are necessary information needs missing?), hop separation (are distinct dependencies represented?), redundancy, unsupported assumptions, and entity identity (are people, places, dates, and relations distinguished correctly?).\n\nStage 2: for each requirement assess whether visible evidence actually states it, partially supports it, contradicts it, or is unclear; record evidence IDs. Note alternative sufficient evidence and whether the question is semantically answerable from the visible passages. Do not infer support from identifier overlap alone.\n\nStage 3: compare independent judgments with the model assessment and annotated support. This stage is retrospective and must not revise earlier ratings silently.\n"""
    (output_dir / "rating_guide.md").write_text(guide, encoding="utf-8")
    manifest = {"schema_version": "ua003f-discrepancy-review-v1", "seed": seed,
        "record_count": len(selected), "counts_by_type": {kind: sum(
            str(primary[qid].get("case_type", "")).startswith(kind) for qid in selected) for kind in by_type},
        "sampling": "fully-supported model assessments with incomplete annotated support, excluding original packet; hash order",
        "representative_population_sample": False, "human_ratings_filled": False,
        "stages": ["question and requirements", "visible evidence and independent judgments",
                   "model assessments and annotated support"],
        "files": ["stage1_requirements.jsonl", "stage2_evidence.jsonl", "stage3_comparison.jsonl",
                  "mapping_key.json", "rating_guide.md"]}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
