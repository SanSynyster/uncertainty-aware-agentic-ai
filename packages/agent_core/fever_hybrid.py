"""Bounded lexical hybrid retrieval for the FEVER SQLite sentence corpus."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass

from .fever_corpus import FeverSearchResult, FeverSentence, FeverSQLiteBM25
from .retrieval_bm25 import tokenize

STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "with", "would", "you", "your", "yours",
    "yourself", "yourselves",
})

TITLE_PAGE_CANDIDATE_CAP = 50
SENTENCE_PAGE_CANDIDATE_CAP = 50
CANDIDATE_PAGE_CAP = TITLE_PAGE_CANDIDATE_CAP + SENTENCE_PAGE_CANDIDATE_CAP
SENTENCE_PAGE_POOL_K = 200


@dataclass(frozen=True)
class HybridRetrievalResult:
    """Ranked records plus stage timings and candidate diagnostics."""

    results: tuple[FeverSearchResult, ...]
    candidate_pages: tuple[str, ...]
    page_sources: dict[str, tuple[str, ...]]
    candidate_sentence_count: int
    candidate_sentence_ids: tuple[str, ...]
    candidate_generation_seconds: float
    reranking_seconds: float
    informative_terms: tuple[str, ...]


def _match_query(terms: tuple[str, ...], field: str) -> str:
    return " OR ".join(f'{field} : "{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


def _informative_terms(query: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(term for term in tokenize(query) if len(term) > 1 and term not in STOPWORDS))


def _entity_terms(query: str) -> tuple[str, ...]:
    capitalized = re.findall(r"\b[A-Z][A-Za-z0-9]+\b", query)
    return tuple(dict.fromkeys(
        token for word in capitalized for token in tokenize(word)
        if len(token) > 1 and token not in STOPWORDS
    ))


def _candidate_page_names(
    index: FeverSQLiteBM25, terms: tuple[str, ...],
) -> tuple[list[str], list[str], dict[str, tuple[str, ...]], tuple[FeverSearchResult, ...]]:
    title_rows = index.connection.execute(
        "SELECT page_title,MIN(rank) AS score FROM fever_sentences "
        "WHERE fever_sentences MATCH ? AND rank MATCH 'bm25(0,0,0,0,1,0)' "
        "GROUP BY page_title ORDER BY score ASC,page_title ASC LIMIT ?",
        (_match_query(terms, "title"), TITLE_PAGE_CANDIDATE_CAP),
    ).fetchall()
    title_pages = [row["page_title"] for row in title_rows]
    sentence_hits = index.search(" ".join(terms), top_k=SENTENCE_PAGE_POOL_K)
    sentence_pages: list[str] = []
    for hit in sentence_hits:
        page = hit.sentence.page_title
        if page not in sentence_pages:
            sentence_pages.append(page)
        if len(sentence_pages) == SENTENCE_PAGE_CANDIDATE_CAP:
            break
    sources: dict[str, set[str]] = defaultdict(set)
    candidates: list[str] = []
    title_set, sentence_set = set(title_pages), set(sentence_pages)
    for position in range(max(len(title_pages), len(sentence_pages))):
        for source, pages in (("title", title_pages), ("sentence", sentence_pages)):
            if position < len(pages):
                page = pages[position]
                sources[page].add(source)
                if page not in candidates and len(candidates) < CANDIDATE_PAGE_CAP:
                    candidates.append(page)
    for page in candidates:
        if page in title_set and page in sentence_set:
            sources[page] = {"title", "sentence"}
    page_sources = {page: tuple(sorted(sources[page])) for page in candidates}
    bounded_hits = tuple(hit for hit in sentence_hits if hit.sentence.page_title in page_sources)
    return title_pages, sentence_pages, page_sources, bounded_hits


def _collect_page_sentences(
    sentence_hits: tuple[FeverSearchResult, ...],
) -> tuple[FeverSentence, ...]:
    """Use only the bounded FTS candidate pool; page recall is measured separately."""
    return tuple(hit.sentence for hit in sentence_hits)


def retrieve_hybrid(
    index: FeverSQLiteBM25,
    query: str,
    *,
    top_k: int = 20,
    exclude_document_ids: tuple[str, ...] = (),
) -> HybridRetrievalResult:
    """Generate title/lexical page candidates, collect bounded page sentences, rerank lexically."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    terms = _informative_terms(query)
    if not terms or top_k == 0:
        return HybridRetrievalResult((), (), {}, 0, (), 0.0, 0.0, terms)

    started = time.monotonic()
    entity_terms = _entity_terms(query)
    title_pages, sentence_pages, page_sources, sentence_hits = _candidate_page_names(index, terms)
    pages = tuple(page_sources)
    candidate_rows = _collect_page_sentences(sentence_hits)
    candidate_sentence_ids = tuple(sentence.document_id for sentence in candidate_rows)
    generation_seconds = time.monotonic() - started

    rank_started = time.monotonic()
    excluded = set(exclude_document_ids)
    query_terms = set(terms)
    query_bigrams = set(zip(terms, terms[1:]))
    entity_set = set(entity_terms)
    ranked: list[tuple[tuple[object, ...], FeverSearchResult]] = []
    for sentence in candidate_rows:
        document_id = sentence.document_id
        if document_id in excluded:
            continue
        page_terms = set(tokenize(sentence.page_title.replace("_", " ")))
        sentence_tokens = tokenize(sentence.text)
        sentence_term_set = set(sentence_tokens)
        entity_hits = len(entity_set & page_terms)
        title_hits = len(query_terms & page_terms)
        sentence_hits = len(query_terms & sentence_term_set)
        bigram_hits = sum(
            (sentence_tokens[position], sentence_tokens[position + 1]) in query_bigrams
            for position in range(len(sentence_tokens) - 1)
        )
        ordering = (-entity_hits, -bigram_hits, -sentence_hits, -title_hits, document_id)
        result = FeverSearchResult(
            sentence=sentence,
            score=float(entity_hits * 1_000_000 + bigram_hits * 10_000 + sentence_hits * 100 + title_hits),
            rank=0,
        )
        ranked.append((ordering, result))
    ranked.sort(key=lambda item: item[0])
    selected = tuple(
        FeverSearchResult(result.sentence, result.score, rank)
        for rank, (_, result) in enumerate(ranked[:top_k], start=1)
    )
    reranking_seconds = time.monotonic() - rank_started
    return HybridRetrievalResult(
        results=selected,
        candidate_pages=pages,
        page_sources=page_sources,
        candidate_sentence_count=len(candidate_rows),
        candidate_sentence_ids=candidate_sentence_ids,
        candidate_generation_seconds=generation_seconds,
        reranking_seconds=reranking_seconds,
        informative_terms=terms,
    )
