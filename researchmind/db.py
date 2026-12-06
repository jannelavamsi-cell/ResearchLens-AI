"""SQLite + FTS5 relational & vector storage for ResearchMind / ResearchLens AI."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    file_hash TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    title TEXT DEFAULT '',
    authors TEXT DEFAULT '',
    year INTEGER,
    venue TEXT DEFAULT '',
    doi TEXT DEFAULT '',
    abstract TEXT DEFAULT '',
    summary TEXT DEFAULT '',
    n_pages INTEGER DEFAULT 0,
    status TEXT DEFAULT 'queued',
    status_message TEXT DEFAULT '',
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_papers_collection ON papers(collection_id);
CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    text TEXT NOT NULL,
    is_ocr INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_pages_paper ON pages(paper_id, page_number);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER DEFAULT 1,
    page_end INTEGER DEFAULT 1,
    section_name TEXT DEFAULT 'General',
    content TEXT NOT NULL,
    token_count INTEGER DEFAULT 0,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_col ON chunks(collection_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    chunk_id UNINDEXED,
    paper_id UNINDEXED,
    collection_id UNINDEXED
);
CREATE TABLE IF NOT EXISTS extractions (
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    field_name TEXT NOT NULL,
    value TEXT NOT NULL,
    evidence_quote TEXT DEFAULT '',
    page INTEGER DEFAULT 1,
    confidence REAL DEFAULT 1.0,
    source_section TEXT DEFAULT '',
    verified INTEGER DEFAULT 0,
    user_override INTEGER DEFAULT 0,
    updated_at TEXT,
    PRIMARY KEY (paper_id, field_name)
);
CREATE TABLE IF NOT EXISTS keywords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    keyword TEXT NOT NULL,
    score REAL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_keywords_paper ON keywords(paper_id);
CREATE TABLE IF NOT EXISTS results_tables (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    page_number INTEGER DEFAULT 1,
    table_index INTEGER DEFAULT 1,
    table_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tables_paper ON results_tables(paper_id);
CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations_json TEXT DEFAULT '[]',
    verification_json TEXT DEFAULT '{}',
    created_at TEXT
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DBManager:
    """Thread-safe SQLite manager with FTS5 lexical search and float32 embedding storage."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else Path(DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as c:
            c.executescript(SCHEMA)

    # ---------------- collections ----------------
    def list_collections(self) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute("SELECT * FROM collections ORDER BY created_at ASC, name ASC").fetchall()
        return [dict(r) for r in rows]

    def create_collection(self, name: str, description: str = "") -> str:
        clean = name.strip() or "Default Workspace"
        with self.connect() as c:
            existing = c.execute(
                "SELECT id FROM collections WHERE LOWER(name) = LOWER(?)",
                (clean,),
            ).fetchone()
            if existing:
                return str(existing["id"])
            cid = uuid.uuid4().hex[:12]
            c.execute(
                "INSERT INTO collections (id, name, description, created_at) VALUES (?, ?, ?, ?)",
                (cid, clean, description.strip(), _now()),
            )
            return cid

    def collection_exists(self, name: str) -> bool:
        clean = name.strip()
        with self.connect() as c:
            r = c.execute("SELECT 1 FROM collections WHERE LOWER(name) = LOWER(?)", (clean,)).fetchone()
        return r is not None

    def delete_collection(self, collection_id: str) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM chunks_fts WHERE collection_id=?", (collection_id,))
            c.execute("DELETE FROM collections WHERE id=?", (collection_id,))

    def get_collection_stats(self, collection_id: str) -> dict[str, Any]:
        with self.connect() as c:
            papers = [
                dict(r)
                for r in c.execute(
                    "SELECT * FROM papers WHERE collection_id=? ORDER BY created_at DESC",
                    (collection_id,),
                ).fetchall()
            ]
            pids = [p["id"] for p in papers]
            pages_count = sum(int(p.get("n_pages") or 0) for p in papers)
            ready_papers = sum(1 for p in papers if p.get("status") == "ready")
            chunks_count = int(
                c.execute("SELECT COUNT(*) FROM chunks WHERE collection_id=?", (collection_id,)).fetchone()[0]
            )
            if pids:
                ph = ",".join("?" * len(pids))
                keywords_count = int(
                    c.execute(f"SELECT COUNT(*) FROM keywords WHERE paper_id IN ({ph})", pids).fetchone()[0]
                )
                extractions_count = int(
                    c.execute(f"SELECT COUNT(*) FROM extractions WHERE paper_id IN ({ph})", pids).fetchone()[0]
                )
                verified_extractions = int(
                    c.execute(
                        f"SELECT COUNT(*) FROM extractions WHERE paper_id IN ({ph}) AND verified=1",
                        pids,
                    ).fetchone()[0]
                )
                tables_count = int(
                    c.execute(f"SELECT COUNT(*) FROM results_tables WHERE paper_id IN ({ph})", pids).fetchone()[0]
                )
            else:
                keywords_count = extractions_count = verified_extractions = tables_count = 0

            recent_q_rows = c.execute(
                """
                SELECT m.content, m.created_at FROM chat_messages m
                JOIN chat_sessions s ON s.id = m.session_id
                WHERE s.collection_id = ? AND m.role = 'user'
                ORDER BY m.id DESC LIMIT 5
                """,
                (collection_id,),
            ).fetchall()
            chat_questions = int(
                c.execute(
                    """
                    SELECT COUNT(*) FROM chat_messages m
                    JOIN chat_sessions s ON s.id = m.session_id
                    WHERE s.collection_id = ? AND m.role = 'user'
                    """,
                    (collection_id,),
                ).fetchone()[0]
            )
        return {
            "papers_count": len(papers),
            "pages_count": pages_count,
            "ready_papers": ready_papers,
            "chunks_count": chunks_count,
            "keywords_count": keywords_count,
            "extractions_count": extractions_count,
            "verified_extractions": verified_extractions,
            "unverified_extractions": max(0, extractions_count - verified_extractions),
            "tables_count": tables_count,
            "chat_questions": chat_questions,
            "recent_papers": papers[:5],
            "recent_questions": [dict(r) for r in recent_q_rows],
        }

    # ---------------- papers ----------------
    def get_paper_by_hash(self, collection_id: str, file_hash: str) -> dict[str, Any] | None:
        with self.connect() as c:
            r = c.execute(
                "SELECT * FROM papers WHERE collection_id=? AND file_hash=?",
                (collection_id, file_hash),
            ).fetchone()
        return dict(r) if r else None

    def insert_paper(
        self,
        collection_id: str,
        file_hash: str,
        filename: str,
        file_path: str,
        title: str = "",
    ) -> str:
        pid = uuid.uuid4().hex[:12]
        with self.connect() as c:
            c.execute(
                """
                INSERT INTO papers (id, collection_id, file_hash, filename, file_path, title, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (pid, collection_id, file_hash, filename, file_path, title or filename, _now()),
            )
        return pid

    def update_paper_status(self, paper_id: str, status: str, status_message: str = "") -> None:
        with self.connect() as c:
            c.execute(
                "UPDATE papers SET status=?, status_message=? WHERE id=?",
                (status, status_message[:500], paper_id),
            )

    def update_paper_metadata(
        self,
        paper_id: str,
        title: str | None = None,
        authors: str | None = None,
        year: int | None = None,
        venue: str | None = None,
        doi: str | None = None,
        n_pages: int | None = None,
        abstract: str | None = None,
        summary: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> None:
        fields: dict[str, Any] = {}
        if title is not None:
            fields["title"] = title
        if authors is not None:
            fields["authors"] = authors
        if year is not None:
            fields["year"] = year
        if venue is not None:
            fields["venue"] = venue
        if doi is not None:
            fields["doi"] = doi
        if n_pages is not None:
            fields["n_pages"] = n_pages
        if abstract is not None:
            fields["abstract"] = abstract
        if summary is not None:
            fields["summary"] = summary
        if metadata_json is not None:
            fields["metadata_json"] = json.dumps(metadata_json)
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.connect() as c:
            c.execute(f"UPDATE papers SET {cols} WHERE id=?", (*fields.values(), paper_id))

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            r = c.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
        return dict(r) if r else None

    def list_papers(self, collection_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM papers"
        args: list[Any] = []
        if collection_id:
            sql += " WHERE collection_id=?"
            args.append(collection_id)
        sql += " ORDER BY created_at DESC"
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def delete_paper(self, paper_id: str) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM chunks_fts WHERE paper_id=?", (paper_id,))
            c.execute("DELETE FROM papers WHERE id=?", (paper_id,))

    # ---------------- pages ----------------
    def insert_pages(self, paper_id: str, pages: list[Any]) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM pages WHERE paper_id=?", (paper_id,))
            for p in pages:
                pno = p["page_number"] if isinstance(p, dict) else p.page_number
                txt = p["text"] if isinstance(p, dict) else p.text
                ocr = int(bool(p.get("is_ocr", False) if isinstance(p, dict) else getattr(p, "is_ocr", False)))
                c.execute(
                    "INSERT INTO pages (paper_id, page_number, text, is_ocr) VALUES (?, ?, ?, ?)",
                    (paper_id, pno, txt, ocr),
                )

    def get_pages(self, paper_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT page_number, text, is_ocr FROM pages WHERE paper_id=? ORDER BY page_number ASC",
                (paper_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------------- chunks ----------------
    def insert_chunks(
        self,
        chunks: list[Any],
        embeddings: list[list[float]] | None = None,
        collection_id: str = "",
    ) -> None:
        if not chunks:
            return
        first = chunks[0]
        paper_id = first["paper_id"] if isinstance(first, dict) else first.paper_id
        with self.connect() as c:
            if not collection_id:
                row = c.execute("SELECT collection_id FROM papers WHERE id=?", (paper_id,)).fetchone()
                collection_id = str(row["collection_id"]) if row else ""
            c.execute("DELETE FROM chunks_fts WHERE paper_id=?", (paper_id,))
            c.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
            for i, ch in enumerate(chunks):
                d = ch if isinstance(ch, dict) else ch.model_dump()
                cid = str(d.get("id") or f"{paper_id}_{i}")
                text = d.get("text") or d.get("content") or ""
                emb_blob = None
                if embeddings is not None and i < len(embeddings) and embeddings[i] is not None:
                    emb_blob = np.asarray(embeddings[i], dtype=np.float32).tobytes()
                c.execute(
                    """
                    INSERT INTO chunks (id, paper_id, collection_id, chunk_index, page_start, page_end, section_name, content, token_count, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        paper_id,
                        collection_id,
                        int(d.get("chunk_index", i)),
                        int(d.get("page_start", 1)),
                        int(d.get("page_end", d.get("page_start", 1))),
                        str(d.get("section_name", "General")),
                        text,
                        int(d.get("token_count", max(1, len(text) // 4))),
                        emb_blob,
                    ),
                )
                c.execute(
                    "INSERT INTO chunks_fts (content, chunk_id, paper_id, collection_id) VALUES (?, ?, ?, ?)",
                    (text, cid, paper_id, collection_id),
                )

    def update_chunks_embeddings(self, id_to_vec: dict[str, list[float]]) -> None:
        if not id_to_vec:
            return
        with self.connect() as c:
            for cid, vec in id_to_vec.items():
                blob = np.asarray(vec, dtype=np.float32).tobytes()
                c.execute("UPDATE chunks SET embedding=? WHERE id=?", (blob, cid))

    def get_chunks(self, paper_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                """
                SELECT ch.id, ch.paper_id, ch.collection_id, ch.chunk_index, ch.page_start, ch.page_end,
                       ch.section_name, ch.content AS text, ch.token_count, p.title AS paper_title
                FROM chunks ch JOIN papers p ON p.id = ch.paper_id
                WHERE ch.paper_id=? ORDER BY ch.chunk_index ASC
                """,
                (paper_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_chunks(
        self,
        collection_id: str | None = None,
        paper_ids: list[str] | None = None,
        with_embeddings: bool = False,
    ) -> list[dict[str, Any]]:
        cols = (
            "ch.id, ch.paper_id, ch.collection_id, ch.chunk_index, ch.page_start, ch.page_end, "
            "ch.section_name, ch.content AS text, ch.token_count, p.title AS paper_title, p.year, p.authors"
        )
        if with_embeddings:
            cols += ", ch.embedding"
        sql = f"SELECT {cols} FROM chunks ch JOIN papers p ON p.id = ch.paper_id WHERE 1=1"
        args: list[Any] = []
        if collection_id:
            sql += " AND ch.collection_id=?"
            args.append(collection_id)
        if paper_ids:
            sql += f" AND ch.paper_id IN ({','.join('?' * len(paper_ids))})"
            args.extend(paper_ids)
        sql += " ORDER BY ch.paper_id, ch.chunk_index"
        with self.connect() as c:
            rows = [dict(r) for r in c.execute(sql, args).fetchall()]
        if with_embeddings:
            for r in rows:
                b = r.pop("embedding", None)
                r["vec"] = np.frombuffer(b, dtype=np.float32) if b else None
        return rows

    def fts_search(
        self,
        query: str,
        collection_id: str | None = None,
        paper_ids: list[str] | None = None,
        limit: int = 50,
    ) -> list[tuple[str, float]]:
        """SQLite FTS5 BM25 search returning [(chunk_id, positive_score)]."""
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
        if not terms:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in terms[:30])
        sql = "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ?"
        args: list[Any] = [fts_q]
        if collection_id:
            sql += " AND collection_id=?"
            args.append(collection_id)
        if paper_ids:
            sql += f" AND paper_id IN ({','.join('?' * len(paper_ids))})"
            args.extend(paper_ids)
        sql += " ORDER BY s LIMIT ?"
        args.append(limit)
        with self.connect() as c:
            try:
                return [(str(r[0]), -float(r[1])) for r in c.execute(sql, args).fetchall()]
            except sqlite3.OperationalError:
                return []

    # ---------------- tables ----------------
    def delete_results_tables(self, paper_id: str) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM results_tables WHERE paper_id=?", (paper_id,))

    def insert_results_table(self, paper_id: str, page_number: int, table_index: int, table_json: str) -> str:
        tid = uuid.uuid4().hex[:12]
        with self.connect() as c:
            c.execute(
                "INSERT INTO results_tables (id, paper_id, page_number, table_index, table_json) VALUES (?, ?, ?, ?, ?)",
                (tid, paper_id, page_number, table_index, table_json),
            )
        return tid

    def get_results_tables(self, paper_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT * FROM results_tables WHERE paper_id=? ORDER BY page_number, table_index",
                (paper_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = json.loads(r["table_json"])
            d["id"] = r["id"]
            d["paper_id"] = r["paper_id"]
            d.setdefault("page_number", r["page_number"])
            d.setdefault("table_index", r["table_index"])
            out.append(d)
        return out

    # ---------------- extractions ----------------
    def save_extractions(self, paper_id: str, fields: dict[str, Any], preserve_overrides: bool = True) -> None:
        existing = self.get_extractions(paper_id) if preserve_overrides else {}
        with self.connect() as c:
            for fname, val in fields.items():
                if preserve_overrides and fname in existing and existing[fname].get("user_override"):
                    continue
                d = val if isinstance(val, dict) else val.model_dump()
                c.execute(
                    """
                    INSERT OR REPLACE INTO extractions
                    (paper_id, field_name, value, evidence_quote, page, confidence, source_section, verified, user_override, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper_id,
                        fname,
                        d.get("value", "Not stated in paper"),
                        d.get("evidence_quote", ""),
                        int(d.get("page", 1)),
                        float(d.get("confidence", 1.0)),
                        d.get("source_section") or "",
                        int(bool(d.get("verified", False))),
                        int(bool(d.get("user_override", False))),
                        _now(),
                    ),
                )

    def get_extractions(self, paper_id: str) -> dict[str, dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute("SELECT * FROM extractions WHERE paper_id=?", (paper_id,)).fetchall()
        return {r["field_name"]: dict(r) for r in rows}

    def update_user_override(self, paper_id: str, field_name: str, value: str, page: int) -> None:
        with self.connect() as c:
            c.execute(
                """
                INSERT OR REPLACE INTO extractions
                (paper_id, field_name, value, evidence_quote, page, confidence, source_section, verified, user_override, updated_at)
                VALUES (?, ?, ?, ?, ?, 1.0, 'Researcher Override', 1, 1, ?)
                """,
                (paper_id, field_name, value, value, page, _now()),
            )

    # ---------------- keywords ----------------
    def save_keywords(self, paper_id: str, keywords: list[dict[str, Any]]) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM keywords WHERE paper_id=?", (paper_id,))
            for kw in keywords:
                word = str(kw.get("keyword") or "").strip()
                if word:
                    c.execute(
                        "INSERT INTO keywords (paper_id, keyword, score) VALUES (?, ?, ?)",
                        (paper_id, word, float(kw.get("score", 1.0))),
                    )

    def get_keywords(self, paper_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT keyword, score FROM keywords WHERE paper_id=? ORDER BY score DESC",
                (paper_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_collection_keywords(self, collection_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                """
                SELECT k.paper_id, k.keyword, k.score FROM keywords k
                JOIN papers p ON p.id = k.paper_id
                WHERE p.collection_id=? ORDER BY k.score DESC
                """,
                (collection_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------------- chat sessions ----------------
    def create_chat_session(self, collection_id: str, title: str = "Research Chat") -> str:
        sid = uuid.uuid4().hex[:12]
        with self.connect() as c:
            c.execute(
                "INSERT INTO chat_sessions (id, collection_id, title, created_at) VALUES (?, ?, ?, ?)",
                (sid, collection_id, title, _now()),
            )
        return sid

    def list_chat_sessions(self, collection_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT * FROM chat_sessions WHERE collection_id=? ORDER BY created_at DESC",
                (collection_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as c:
            c.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, citations_json, verification_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(verification or {}),
                    _now(),
                ),
            )

    def get_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT * FROM chat_messages WHERE session_id=? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["citations"] = json.loads(d.pop("citations_json") or "[]")
            d["verification"] = json.loads(d.pop("verification_json") or "{}")
            out.append(d)
        return out


DatabaseManager = DBManager
