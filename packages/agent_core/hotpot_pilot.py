"""Deterministic sentence retrieval and scoring helpers for DEV-011A."""

from __future__ import annotations

import hashlib
import math
import string
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .retrieval_bm25 import tokenize


def sentence_identifier(title: str, sentence_index: int) -> str:
    return f"{title}::sentence:{sentence_index}"


def retrieve_sentences(
    query: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    top_k: int,
    exclude_ids: Sequence[str] = (),
    source_titles: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Return positive BM25 sentence hits, with deterministic identifier ties."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    excluded = set(exclude_ids)
    source_filter = set(source_titles)
    docs: list[tuple[str, str, int, str, tuple[str, ...]]] = []
    for candidate in candidates:
        title = str(candidate["title"])
        if source_filter and title not in source_filter:
            continue
        for index, text in enumerate(candidate["sentences"]):
            identity = sentence_identifier(title, index)
            if identity not in excluded:
                docs.append((identity, title, index, str(text), tokenize(title + " " + str(text))))
    query_terms = Counter(tokenize(query))
    if top_k == 0 or not docs:
        return []
    if not query_terms and source_filter:
        return [
            {"evidence_id": identity, "title": title, "sentence_index": index, "text": text, "score": 0.0, "rank": rank}
            for rank, (identity, title, index, text, _) in enumerate(docs[:top_k], 1)
        ]
    if not query_terms:
        return []
    n_docs = len(docs)
    df = Counter(term for _, _, _, _, terms in docs for term in set(terms))
    average_length = sum(len(row[4]) for row in docs) / n_docs
    ranked: list[tuple[float, str, str, int, str]] = []
    k1, b = 1.5, 0.75
    for identity, title, index, text, terms in docs:
        frequencies = Counter(terms)
        length = len(terms)
        score = 0.0
        for term, query_frequency in query_terms.items():
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            inverse_frequency = math.log1p((n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += query_frequency * inverse_frequency * frequency * (k1 + 1) / denominator
        if score > 0:
            ranked.append((score, identity, title, index, text))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [
        {"evidence_id": identity, "title": title, "sentence_index": index, "text": text, "score": score, "rank": rank}
        for rank, (score, identity, title, index, text) in enumerate(ranked[:top_k], 1)
    ]


def answer_normalize(answer: str) -> str:
    lowered = answer.lower()
    no_punctuation = "".join(char for char in lowered if char not in string.punctuation)
    return " ".join(word for word in no_punctuation.split() if word not in {"a", "an", "the"})


def answer_scores(prediction: str, gold: str) -> dict[str, float | bool]:
    pred = answer_normalize(prediction)
    ref = answer_normalize(gold)
    pred_tokens = pred.split()
    gold_tokens = ref.split()
    no_partial = {"yes", "no", "noanswer"}
    if pred in no_partial and pred != ref or ref in no_partial and pred != ref:
        return {"exact_match": pred == ref, "f1": 0.0}
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return {"exact_match": pred == ref, "f1": 0.0}
    precision = overlap / len(pred_tokens) if pred_tokens else float(not gold_tokens)
    recall = overlap / len(gold_tokens) if gold_tokens else float(not pred_tokens)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"exact_match": pred == ref, "f1": f1}


def citations_to_ids(citations: object, alias_map: Mapping[str, str]) -> tuple[list[str], bool]:
    if not isinstance(citations, list) or any(not isinstance(item, str) for item in citations):
        return [], False
    valid = all(item in alias_map for item in citations) and len(citations) == len(set(citations))
    return [alias_map[item] for item in citations if item in alias_map], valid


def evidence_metrics(predicted: Sequence[str], gold: Sequence[str]) -> dict[str, float | int | bool]:
    predicted_set, gold_set = set(predicted), set(gold)
    hits = len(predicted_set & gold_set)
    precision = hits / len(predicted_set) if predicted_set else 0.0
    recall = hits / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "predicted_count": len(predicted_set), "gold_count": len(gold_set), "hits": hits,
        "precision": precision, "recall": recall, "f1": f1,
        "complete_supporting_facts": bool(gold_set) and gold_set <= predicted_set,
    }


def stable_alias(evidence_id: str) -> str:
    return "S" + hashlib.sha256(evidence_id.encode("utf-8")).hexdigest()[:10]
