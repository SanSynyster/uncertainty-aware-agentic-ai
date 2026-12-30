"""Streaming FEVER sentence adapter and deterministic local SQLite BM25 index.

FEVER's June 2017 Wikipedia archive is multi-gigabyte when expanded. This
adapter reads the official ZIP members in lexical order and keeps the index on
disk; it does not materialize the corpus or load claim annotations.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from .retrieval_bm25 import tokenize

FEVER_DATASET_VERSION = "fever-wikipedia-june-2017-v2"
_SUPPORTED_DATASET_VERSIONS = {"fever-wikipedia-june-2017-v1", FEVER_DATASET_VERSION}
FEVER_SNAPSHOT = 201706
_PAGE_MEMBER = re.compile(r"^wiki-pages/wiki-[0-9]+\.jsonl$")


@dataclass(frozen=True)
class FeverSentence:
    """One original FEVER sentence with a stable page/sentence identity."""

    page_title: str
    sentence_id: int
    text: str
    source_member: str

    @property
    def document_id(self) -> str:
        return f"{self.page_title}::sentence:{self.sentence_id}"

    def visible_record(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "page_title": self.page_title,
            "sentence_id": self.sentence_id,
            "text": self.text,
        }


@dataclass(frozen=True)
class FeverSearchResult:
    """Retrieved exact sentence and the source ZIP member that contained it."""

    sentence: FeverSentence
    score: float
    rank: int


def parse_wiki_page(row: Mapping[str, object], source_member: str) -> Iterator[FeverSentence]:
    """Parse a FEVER wiki-pages JSON object without altering sentence text."""
    title = row.get("id")
    lines = row.get("lines")
    if not isinstance(title, str) or not title:
        raise ValueError("FEVER wiki page requires a non-empty id string")
    if not isinstance(lines, str):
        raise ValueError("FEVER wiki page requires its original lines string")
    seen: dict[int, str] = {}
    for raw_line in lines.splitlines():
        if not raw_line:
            continue
        sentence_id_text, separator, payload = raw_line.partition("\t")
        if not separator:
            raise ValueError("FEVER lines entries must contain a tab delimiter")
        if not sentence_id_text.isdecimal():
            # Some non-sentence rows do not have a numeric FEVER sentence id.
            continue
        # After sentence_id, the first field is the exact sentence text. Later
        # tab-separated fields are FEVER annotation metadata (for example,
        # extracted entities and relations), not part of the visible sentence.
        sentence_text = payload.partition("\t")[0]
        sentence_id = int(sentence_id_text)
        if sentence_id in seen:
            if seen[sentence_id] != sentence_text:
                raise ValueError("FEVER page reuses a sentence id for different text")
            # The source repeats the same sentence once per extracted entity
            # relation and often once without metadata. Keep one exact record.
            continue
        seen[sentence_id] = sentence_text
        if sentence_text.strip():
            yield FeverSentence(title, sentence_id, sentence_text, source_member)


def iter_archive_sentences(archive_path: Path) -> Iterator[FeverSentence]:
    """Yield non-empty sentences from the official FEVER ZIP in stable order."""
    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(name for name in archive.namelist() if _PAGE_MEMBER.fullmatch(name))
        if not members:
            raise ValueError("No official wiki-pages/wiki-NNN.jsonl members found")
        for member in members:
            with archive.open(member) as binary_stream:
                text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8", newline="")
                for line in text_stream:
                    page = json.loads(line)
                    if not isinstance(page, dict):
                        raise ValueError("FEVER wiki JSONL rows must be objects")
                    if not page.get("id") and not page.get("lines") and not page.get("text"):
                        # The official archive contains one empty sentinel row.
                        continue
                    yield from parse_wiki_page(page, member)


def archive_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FeverSQLiteBM25:
    """Disk-backed deterministic FTS5 BM25 over the FEVER sentence snapshot.

    FTS5 uses its documented ``unicode61`` tokenizer and BM25 implementation.
    Title tokens have weight 2 and sentence tokens weight 1. Results sort by
    ascending (negative) FTS5 BM25 score, then stable document id. The index
    stores no claim labels, evidence annotations, or split-specific metadata.
    """

    def __init__(self, database_path: Path) -> None:
        if not database_path.is_file():
            raise FileNotFoundError(database_path)
        self.database_path = database_path
        self.connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
        self.connection.row_factory = sqlite3.Row
        self._verify_schema()

    @staticmethod
    def build(archive_path: Path, database_path: Path, *, batch_size: int = 4000) -> dict[str, object]:
        """Create a new FTS5 index by streaming the archive; never overwrite."""
        if database_path.exists():
            raise FileExistsError("Refusing to overwrite an existing FEVER index")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        database_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = database_path.with_suffix(database_path.suffix + ".tmp")
        if temporary.exists():
            raise FileExistsError("An earlier temporary index exists; preserve and inspect it")
        archive_hash = archive_sha256(archive_path)
        connection = sqlite3.connect(temporary)
        sentence_count = 0
        page_count = 0
        batch: list[tuple[str, str, int, str, str, str]] = []
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(
                "CREATE VIRTUAL TABLE fever_sentences USING fts5("
                "document_id UNINDEXED, page_title UNINDEXED, sentence_id UNINDEXED, "
                "source_member UNINDEXED, title, text, "
                "tokenize='unicode61 remove_diacritics 0')"
            )
            connection.execute("CREATE TABLE fever_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            for sentence in iter_archive_sentences(archive_path):
                batch.append((sentence.document_id, sentence.page_title, sentence.sentence_id,
                              sentence.source_member, sentence.page_title, sentence.text))
                sentence_count += 1
                if len(batch) >= batch_size:
                    connection.executemany(
                        "INSERT INTO fever_sentences "
                        "(document_id,page_title,sentence_id,source_member,title,text) "
                        "VALUES (?,?,?,?,?,?)", batch
                    )
                    connection.commit()
                    batch.clear()
            if batch:
                connection.executemany(
                    "INSERT INTO fever_sentences "
                    "(document_id,page_title,sentence_id,source_member,title,text) "
                    "VALUES (?,?,?,?,?,?)", batch
                )
                connection.commit()
            page_count = connection.execute("SELECT count(DISTINCT page_title) FROM fever_sentences").fetchone()[0]
            metadata: dict[str, str] = {
                "dataset_version": FEVER_DATASET_VERSION,
                "snapshot": str(FEVER_SNAPSHOT),
                "archive_sha256": archive_hash,
                "sentence_count": str(sentence_count),
                "page_count_with_nonempty_sentences": str(page_count),
                "index": "SQLite FTS5 BM25",
                "tokenizer": "unicode61 remove_diacritics 0",
                "title_weight": "2.0",
                "sentence_weight": "1.0",
            }
            connection.executemany(
                "INSERT INTO fever_metadata(key,value) VALUES (?,?)", metadata.items()
            )
            connection.commit()
            connection.close()
            temporary.replace(database_path)
            return metadata
        except BaseException:
            connection.close()
            raise

    def _verify_schema(self) -> None:
        rows = self.connection.execute("SELECT key,value FROM fever_metadata").fetchall()
        self.metadata = {row["key"]: row["value"] for row in rows}
        if self.metadata.get("dataset_version") not in _SUPPORTED_DATASET_VERSIONS:
            raise ValueError("FEVER database version does not match the frozen adapter")
        if self.metadata.get("tokenizer") != "unicode61 remove_diacritics 0":
            raise ValueError("FEVER database tokenizer differs from the frozen adapter")

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        exclude_document_ids: tuple[str, ...] = (),
    ) -> tuple[FeverSearchResult, ...]:
        """Return exact matching sentences in stable deterministic rank order."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        terms = tuple(dict.fromkeys(tokenize(query)))
        if not terms or top_k == 0:
            return ()
        match_query = " OR ".join(
            f'title : "{term.replace(chr(34), chr(34) * 2)}" OR '
            f'text : "{term.replace(chr(34), chr(34) * 2)}"'
            for term in terms
        )
        exclusion = tuple(sorted(set(exclude_document_ids)))
        exclusion_sql = (
            " AND document_id NOT IN (" + ",".join("?" for _ in exclusion) + ")"
            if exclusion else ""
        )
        rows = self.connection.execute(
            "SELECT document_id,page_title,sentence_id,text,source_member,"
            "bm25(fever_sentences,0.0,0.0,0.0,0.0,2.0,1.0) AS rank "
            "FROM fever_sentences WHERE fever_sentences MATCH ? " + exclusion_sql +
            " ORDER BY rank ASC, document_id ASC LIMIT ?",
            (match_query, *exclusion, top_k),
        ).fetchall()
        return tuple(
            FeverSearchResult(
                sentence=FeverSentence(
                    page_title=row["page_title"], sentence_id=int(row["sentence_id"]),
                    text=row["text"], source_member=row["source_member"],
                ),
                score=-float(row["rank"]),
                rank=index,
            )
            for index, row in enumerate(rows, start=1)
        )

    def search_page_first(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidate_page_limit: int = 50,
        exclude_document_ids: tuple[str, ...] = (),
    ) -> tuple[FeverSearchResult, ...]:
        """Rank title-matched pages first, then sentence text within those pages."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        for name, value in (("top_k", top_k), ("candidate_page_limit", candidate_page_limit)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        terms = tuple(dict.fromkeys(tokenize(query)))
        if not terms or top_k == 0 or candidate_page_limit == 0:
            return ()

        def match(field: str) -> str:
            return " OR ".join(
                f'{field} : "{term.replace(chr(34), chr(34) * 2)}"' for term in terms
            )

        pages = self.connection.execute(
            "SELECT page_title,MIN(rank) AS score FROM fever_sentences "
            "WHERE fever_sentences MATCH ? AND rank MATCH 'bm25(0,0,0,0,1,0)' "
            "GROUP BY page_title ORDER BY score ASC,page_title ASC LIMIT ?",
            (match("title"), candidate_page_limit),
        ).fetchall()
        titles = tuple(row["page_title"] for row in pages)
        if not titles:
            return ()
        exclusion = tuple(sorted(set(exclude_document_ids)))
        exclusion_sql = (
            " AND document_id NOT IN (" + ",".join("?" for _ in exclusion) + ")"
            if exclusion else ""
        )
        title_slots = ",".join("?" for _ in titles)
        rows = self.connection.execute(
            "SELECT document_id,page_title,sentence_id,text,source_member,rank AS score "
            "FROM fever_sentences WHERE fever_sentences MATCH ? "
            "AND rank MATCH 'bm25(0,0,0,0,0,1)' AND page_title IN (" + title_slots + ")"
            + exclusion_sql + " ORDER BY score ASC,document_id ASC LIMIT ?",
            (match("text"), *titles, *exclusion, top_k),
        ).fetchall()
        return tuple(
            FeverSearchResult(
                sentence=FeverSentence(
                    page_title=row["page_title"], sentence_id=int(row["sentence_id"]),
                    text=row["text"], source_member=row["source_member"],
                ),
                score=-float(row["score"]),
                rank=index,
            )
            for index, row in enumerate(rows, start=1)
        )

    def search_in_pages(
        self,
        query: str,
        page_titles: tuple[str, ...],
        *,
        top_k: int = 10,
        exclude_document_ids: tuple[str, ...] = (),
    ) -> tuple[FeverSearchResult, ...]:
        """Rank exact FEVER sentences by text BM25 within supplied page IDs."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if any(not isinstance(title, str) or not title for title in page_titles):
            raise ValueError("page_titles must contain non-empty strings")
        titles = tuple(dict.fromkeys(page_titles))
        terms = tuple(dict.fromkeys(tokenize(query)))
        if not terms or not titles or top_k == 0:
            return ()
        match_query = " OR ".join(
            f'text : "{term.replace(chr(34), chr(34) * 2)}"' for term in terms
        )
        exclusion = tuple(sorted(set(exclude_document_ids)))
        exclusion_sql = (
            " AND document_id NOT IN (" + ",".join("?" for _ in exclusion) + ")"
            if exclusion else ""
        )
        title_slots = ",".join("?" for _ in titles)
        rows = self.connection.execute(
            "SELECT document_id,page_title,sentence_id,text,source_member,rank AS score "
            "FROM fever_sentences WHERE fever_sentences MATCH ? "
            "AND rank MATCH 'bm25(0,0,0,0,0,1)' AND page_title IN (" + title_slots + ")"
            + exclusion_sql + " ORDER BY score ASC,document_id ASC LIMIT ?",
            (match_query, *titles, *exclusion, top_k),
        ).fetchall()
        return tuple(
            FeverSearchResult(
                sentence=FeverSentence(
                    page_title=row["page_title"], sentence_id=int(row["sentence_id"]),
                    text=row["text"], source_member=row["source_member"],
                ),
                score=-float(row["score"]),
                rank=index,
            )
            for index, row in enumerate(rows, start=1)
        )

    def close(self) -> None:
        self.connection.close()
