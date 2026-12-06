"""
Database Manager for ResearchLens AI.
Handles all relational persistence using SQLite with parameterised queries,
cascading deletes, transaction management, and collection/paper/chunk/extraction CRUD.
"""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from core.logging_config import get_logger
from core.schemas import ExtractedField, PageSchema

logger = get_logger("db_manager")


CURRENT_SCHEMA_VERSION = 4


class DBManager:
    """Manages SQLite connections, schema initialization, and transactional operations."""

    def __init__(self, db_path: str = "data/researchlens.db") -> None:
        self.db_path = db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Provides a managed SQLite connection with WAL mode and foreign keys enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database transaction error: {e}", exc_info=True)
            raise
        finally:
            conn.close()

    def _run_migrations(self, conn: sqlite3.Connection) -> None:
        """Executes versioned database schema migrations sequentially."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                description TEXT NOT NULL
            );
            """
        )
        cur = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version")
        current_v = cur.fetchone()[0]

        if current_v < 1:
            logger.info("Applying Migration 1: Canonical table schema normalization")
            cursor = conn.execute(
                "SELECT id, paper_id, page_number, table_index, table_json FROM results_tables"
            )
            rows = cursor.fetchall()
            for r in rows:
                rid, pid, page_num, t_idx, raw_json = r[0], r[1], r[2], r[3], r[4]
                try:
                    from modules.results_tables import normalize_table_dict

                    data = json.loads(raw_json)
                    if isinstance(data, dict):
                        data["paper_id"] = pid
                        data["page_number"] = page_num
                        data["table_index"] = t_idx
                        norm = normalize_table_dict(data)
                        conn.execute(
                            "UPDATE results_tables SET table_json = ? WHERE id = ?",
                            (json.dumps(norm), rid),
                        )
                except Exception as m_err:
                    logger.warning(f"Migration 1 skipped corrupted table row {rid}: {m_err}")

            conn.execute(
                "INSERT INTO schema_version (version, description) VALUES (?, ?)",
                (1, "Canonical table schema normalization"),
            )
            logger.info("Migration 1 successfully applied.")

        if current_v < 2:
            logger.info("Applying Migration 2: Table defensive filtering, taxonomy classification, and normalization")
            cursor = conn.execute(
                "SELECT id, paper_id, page_number, table_index, table_json FROM results_tables"
            )
            rows = cursor.fetchall()
            for r in rows:
                rid, pid, page_num, t_idx, raw_json = r[0], r[1], r[2], r[3], r[4]
                try:
                    from modules.results_tables import normalize_table_dict

                    data = json.loads(raw_json)
                    if isinstance(data, dict):
                        data["paper_id"] = pid
                        data["page_number"] = page_num
                        data["table_index"] = t_idx
                        norm = normalize_table_dict(data)
                        conn.execute(
                            "UPDATE results_tables SET table_json = ? WHERE id = ?",
                            (json.dumps(norm), rid),
                        )
                except Exception as m_err:
                    logger.warning(f"Migration 2 skipped corrupted table row {rid}: {m_err}")

            conn.execute(
                "INSERT INTO schema_version (version, description) VALUES (?, ?)",
                (2, "Defensive filtering, taxonomy classification, and results normalisation"),
            )
            logger.info("Migration 2 successfully applied.")

        if current_v < 3:
            logger.info("Applying Migration 3: Stable paper numbers & extraction mode/note columns")
            p_cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)").fetchall()}
            if "paper_number" not in p_cols:
                conn.execute("ALTER TABLE papers ADD COLUMN paper_number INTEGER")

            # Backfill stable 1-indexed paper_number per collection in upload order
            col_rows = conn.execute("SELECT DISTINCT collection_id FROM papers").fetchall()
            for (cid,) in col_rows:
                p_rows = conn.execute(
                    "SELECT id, paper_number FROM papers WHERE collection_id = ? ORDER BY created_at ASC, rowid ASC",
                    (cid,),
                ).fetchall()
                next_num = max([r[1] for r in p_rows if r[1] is not None] or [0]) + 1
                for r in p_rows:
                    if r[1] is None:
                        conn.execute("UPDATE papers SET paper_number = ? WHERE id = ?", (next_num, r[0]))
                        next_num += 1

            e_cols = {r[1] for r in conn.execute("PRAGMA table_info(extractions)").fetchall()}
            if "generation_mode" not in e_cols:
                conn.execute("ALTER TABLE extractions ADD COLUMN generation_mode TEXT DEFAULT 'llm'")
            if "verification_note" not in e_cols:
                conn.execute("ALTER TABLE extractions ADD COLUMN verification_note TEXT")

            conn.execute(
                "INSERT INTO schema_version (version, description) VALUES (?, ?)",
                (3, "Stable paper numbers per collection and extraction generation_mode/verification_note"),
            )
            logger.info("Migration 3 successfully applied.")

        if current_v < 4:
            logger.info("Applying Migration 4: Extraction prompt/model/verifier cache version columns")
            e_cols = {r[1] for r in conn.execute("PRAGMA table_info(extractions)").fetchall()}
            if "prompt_version" not in e_cols:
                conn.execute("ALTER TABLE extractions ADD COLUMN prompt_version TEXT")
            if "model_name" not in e_cols:
                conn.execute("ALTER TABLE extractions ADD COLUMN model_name TEXT")
            if "verifier_version" not in e_cols:
                conn.execute("ALTER TABLE extractions ADD COLUMN verifier_version TEXT")

            conn.execute(
                "INSERT INTO schema_version (version, description) VALUES (?, ?)",
                (4, "Extraction prompt_version, model_name, verifier_version cache tracking"),
            )
            logger.info("Migration 4 successfully applied.")

    def get_schema_version(self) -> int:
        """Returns the current applied database schema version number."""
        with self.get_connection() as conn:
            cur = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version")
            return int(cur.fetchone()[0])

    def init_db(self, schema_file: Optional[str] = None) -> None:
        """Executes schema.sql and runs versioned migrations to ensure DB is up to date."""
        if schema_file is None:
            schema_file = str(Path(__file__).parent / "schema.sql")

        with open(schema_file, "r", encoding="utf-8") as f:
            schema_sql = f.read()

        with self.get_connection() as conn:
            conn.executescript(schema_sql)
            # Create default collection if none exists
            cursor = conn.execute("SELECT COUNT(*) FROM collections")
            if cursor.fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO collections (id, name, description) VALUES (?, ?, ?)",
                    (
                        "default-collection",
                        "Default Workspace",
                        "Initial default collection for uploaded research papers.",
                    ),
                )
            self._run_migrations(conn)
        logger.info(f"Database initialized and migrated successfully at {self.db_path}")

    # -----------------------------------------------------------------------
    # Collections Operations
    # -----------------------------------------------------------------------

    def create_collection(self, name: str, description: Optional[str] = None) -> str:
        """Creates a new named workspace collection."""
        collection_id = str(uuid.uuid4())
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO collections (id, name, description) VALUES (?, ?, ?)",
                (collection_id, name.strip(), description),
            )
        logger.info(f"Created collection '{name}' (ID: {collection_id})")
        return collection_id

    def list_collections(self) -> List[Dict[str, Any]]:
        """Returns all registered workspace collections."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, name, description, created_at FROM collections ORDER BY created_at ASC"
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_collection(self, collection_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves details of a single collection by ID."""
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM collections WHERE id = ?", (collection_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def delete_collection(self, collection_id: str) -> bool:
        """Deletes a collection and cascades removal of all associated papers and data."""
        with self.get_connection() as conn:
            cursor = conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
            return cursor.rowcount > 0

    def get_collection_stats(self, collection_id: str) -> Dict[str, Any]:
        """Returns aggregate metrics and recent activity for an active workspace collection."""
        with self.get_connection() as conn:
            p_cur = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(n_pages), 0) FROM papers WHERE collection_id = ?",
                (collection_id,),
            )
            p_row = p_cur.fetchone()
            papers_count = p_row[0] if p_row else 0
            pages_count = p_row[1] if p_row else 0

            r_cur = conn.execute(
                "SELECT COUNT(*) FROM papers WHERE collection_id = ? AND status = 'ready'",
                (collection_id,),
            )
            ready_papers = r_cur.fetchone()[0]

            c_cur = conn.execute(
                """
                SELECT COUNT(*) FROM chunks c
                JOIN papers p ON c.paper_id = p.id
                WHERE p.collection_id = ?
                """,
                (collection_id,),
            )
            chunks_count = c_cur.fetchone()[0]

            k_cur = conn.execute(
                """
                SELECT COUNT(*) FROM keywords k
                JOIN papers p ON k.paper_id = p.id
                WHERE p.collection_id = ?
                """,
                (collection_id,),
            )
            keywords_count = k_cur.fetchone()[0]

            e_cur = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN e.verified = 1 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN e.verified = 0 THEN 1 ELSE 0 END), 0)
                FROM extractions e
                JOIN papers p ON e.paper_id = p.id
                WHERE p.collection_id = ?
                """,
                (collection_id,),
            )
            e_row = e_cur.fetchone()
            extractions_count = e_row[0] if e_row else 0
            verified_extractions = e_row[1] if e_row else 0
            unverified_extractions = e_row[2] if e_row else 0

            t_cur = conn.execute(
                """
                SELECT COUNT(*) FROM results_tables t
                JOIN papers p ON t.paper_id = p.id
                WHERE p.collection_id = ?
                """,
                (collection_id,),
            )
            tables_count = t_cur.fetchone()[0]

            q_cur = conn.execute(
                """
                SELECT COUNT(*) FROM chat_messages m
                JOIN chat_sessions s ON m.session_id = s.id
                WHERE s.collection_id = ? AND m.role = 'user'
                """,
                (collection_id,),
            )
            chat_questions = q_cur.fetchone()[0]

            rec_p_cur = conn.execute(
                """
                SELECT id, title, filename, authors, year, n_pages, status, created_at
                FROM papers WHERE collection_id = ?
                ORDER BY created_at DESC LIMIT 4
                """,
                (collection_id,),
            )
            recent_papers = [dict(r) for r in rec_p_cur.fetchall()]

            rec_q_cur = conn.execute(
                """
                SELECT m.content, m.created_at, s.title as session_title
                FROM chat_messages m
                JOIN chat_sessions s ON m.session_id = s.id
                WHERE s.collection_id = ? AND m.role = 'user'
                ORDER BY m.created_at DESC LIMIT 4
                """,
                (collection_id,),
            )
            recent_questions = [dict(r) for r in rec_q_cur.fetchall()]

            return {
                "papers_count": papers_count,
                "pages_count": pages_count,
                "ready_papers": ready_papers,
                "chunks_count": chunks_count,
                "keywords_count": keywords_count,
                "extractions_count": extractions_count,
                "verified_extractions": verified_extractions,
                "unverified_extractions": unverified_extractions,
                "tables_count": tables_count,
                "chat_questions": chat_questions,
                "recent_papers": recent_papers,
                "recent_questions": recent_questions,
            }

    # -----------------------------------------------------------------------
    # Papers Operations
    # -----------------------------------------------------------------------

    def insert_paper(
        self,
        collection_id: str,
        file_hash: str,
        filename: str,
        file_path: str,
        title: Optional[str] = None,
        n_pages: int = 0,
    ) -> str:
        """Registers a newly uploaded research paper in queued status with a stable collection paper_number."""
        paper_id = str(uuid.uuid4())
        with self.get_connection() as conn:
            cur = conn.execute(
                "SELECT COALESCE(MAX(paper_number), 0) FROM papers WHERE collection_id = ?",
                (collection_id,),
            )
            next_paper_num = int(cur.fetchone()[0]) + 1
            conn.execute(
                """
                INSERT INTO papers (id, collection_id, file_hash, filename, file_path, title, n_pages, paper_number, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued')
                """,
                (
                    paper_id,
                    collection_id,
                    file_hash,
                    filename,
                    file_path,
                    title or filename,
                    n_pages,
                    next_paper_num,
                ),
            )
        logger.info(f"Registered paper '{filename}' (ID: {paper_id}, Paper #{next_paper_num}) in collection {collection_id}")
        return paper_id

    def get_collection_paper_numbers(self, collection_id: str) -> Dict[str, int]:
        """Returns a stable mapping {paper_id: paper_number} for all papers in a collection."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT id, paper_number FROM papers WHERE collection_id = ? ORDER BY COALESCE(paper_number, 999999) ASC, created_at ASC, rowid ASC",
                (collection_id,),
            ).fetchall()
            mapping: Dict[str, int] = {}
            used = {r["paper_number"] for r in rows if r["paper_number"] is not None}
            next_fallback = 1
            for r in rows:
                pnum = r["paper_number"]
                if pnum is None:
                    while next_fallback in used:
                        next_fallback += 1
                    pnum = next_fallback
                    used.add(pnum)
                mapping[r["id"]] = int(pnum)
            return mapping

    def get_paper_by_hash(self, collection_id: str, file_hash: str) -> Optional[Dict[str, Any]]:
        """Checks if a paper with identical hash already exists in the given collection."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM papers WHERE collection_id = ? AND file_hash = ?",
                (collection_id, file_hash),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """Fetches complete paper record by ID."""
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_papers(self, collection_id: str) -> List[Dict[str, Any]]:
        """Returns all papers belonging to a collection."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM papers WHERE collection_id = ? ORDER BY created_at DESC",
                (collection_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def update_paper_status(
        self, paper_id: str, status: str, status_message: Optional[str] = None
    ) -> None:
        """Updates the processing status of a paper ('queued', 'processing', 'ready', 'failed')."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE papers SET status = ?, status_message = ? WHERE id = ?",
                (status, status_message, paper_id),
            )

    def update_paper_metadata(
        self,
        paper_id: str,
        title: Optional[str] = None,
        authors: Optional[str] = None,
        year: Optional[int] = None,
        venue: Optional[str] = None,
        doi: Optional[str] = None,
        n_pages: Optional[int] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Updates bibliographic metadata fields on a paper."""
        meta_str = json.dumps(metadata_json) if metadata_json else None
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE papers SET
                    title = COALESCE(?, title),
                    authors = COALESCE(?, authors),
                    year = COALESCE(?, year),
                    venue = COALESCE(?, venue),
                    doi = COALESCE(?, doi),
                    n_pages = COALESCE(?, n_pages),
                    metadata_json = COALESCE(?, metadata_json)
                WHERE id = ?
                """,
                (title, authors, year, venue, doi, n_pages, meta_str, paper_id),
            )

    def delete_paper(
        self,
        paper_id: str,
        index_dir: Optional[str] = None,
        invalidate_indexes: bool = True,
    ) -> bool:
        """
        Deletes a paper and cascades removal of pages, chunks, extractions, tables, and keywords,
        then rebuilds/invalidates collection search indexes (FAISS + BM25) so deleted chunks
        never remain searchable.
        """
        paper = self.get_paper(paper_id)
        collection_id = paper.get("collection_id") if paper else None

        with self.get_connection() as conn:
            cursor = conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
            deleted = cursor.rowcount > 0

        if deleted and invalidate_indexes and collection_id:
            try:
                from core.config import settings
                from modules.hybrid_search import invalidate_collection_indexes

                resolved_idx_dir = index_dir
                if resolved_idx_dir is None:
                    if Path(self.db_path).resolve() == Path(settings.database_path).resolve():
                        resolved_idx_dir = settings.index_dir

                invalidate_collection_indexes(
                    collection_id=collection_id,
                    db=self,
                    index_dir=resolved_idx_dir,
                )
            except Exception as err:
                logger.warning(f"Index invalidation after deleting paper {paper_id} failed: {err}")

        return deleted

    # -----------------------------------------------------------------------
    # Pages Operations
    # -----------------------------------------------------------------------

    def insert_pages(self, paper_id: str, pages: List[PageSchema]) -> None:
        """Bulk inserts extracted page texts for a paper."""
        records = [
            (str(uuid.uuid4()), paper_id, p.page_number, p.text, 1 if p.is_ocr else 0)
            for p in pages
        ]
        with self.get_connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO pages (id, paper_id, page_number, text, is_ocr)
                VALUES (?, ?, ?, ?, ?)
                """,
                records,
            )

    def get_pages(self, paper_id: str) -> List[Dict[str, Any]]:
        """Retrieves all pages for a paper in page_number order."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM pages WHERE paper_id = ? ORDER BY page_number ASC",
                (paper_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_page_text(self, paper_id: str, page_number: int) -> Optional[str]:
        """Retrieves the extracted text of a specific page."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT text FROM pages WHERE paper_id = ? AND page_number = ?",
                (paper_id, page_number),
            )
            row = cursor.fetchone()
            return row["text"] if row else None

    # -----------------------------------------------------------------------
    # Chunks Operations
    # -----------------------------------------------------------------------

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Bulk inserts section-aware chunks into the database."""
        records = [
            (
                c["id"],
                c["paper_id"],
                c["chunk_index"],
                c["page_start"],
                c["page_end"],
                c["section_name"],
                c["text"],
                c.get("token_count", len(c["text"].split())),
            )
            for c in chunks
        ]
        with self.get_connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (id, paper_id, chunk_index, page_start, page_end, section_name, text, token_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )

    def get_chunks(self, paper_id: str) -> List[Dict[str, Any]]:
        """Retrieves all chunks belonging to a specific paper."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
                (paper_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_all_chunks(self, collection_id: str) -> List[Dict[str, Any]]:
        """Retrieves all chunks for all papers inside a collection (for BM25 / FAISS)."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT c.*, p.title as paper_title, p.authors as paper_authors, p.year as paper_year
                FROM chunks c
                JOIN papers p ON c.paper_id = p.id
                WHERE p.collection_id = ? AND p.status = 'ready'
                ORDER BY p.id, c.chunk_index ASC
                """,
                (collection_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    # -----------------------------------------------------------------------
    # Extractions Operations
    # -----------------------------------------------------------------------

    def insert_or_update_extraction(self, paper_id: str, extraction: ExtractedField) -> None:
        """Inserts or updates a structured research field extraction."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO extractions
                (id, paper_id, field_name, value, evidence_quote, page_number, confidence, source_section, verified, user_override, generation_mode, verification_note, prompt_version, model_name, verifier_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id, field_name) DO UPDATE SET
                    value = excluded.value,
                    evidence_quote = excluded.evidence_quote,
                    page_number = excluded.page_number,
                    confidence = excluded.confidence,
                    source_section = excluded.source_section,
                    verified = excluded.verified,
                    user_override = excluded.user_override,
                    generation_mode = excluded.generation_mode,
                    verification_note = excluded.verification_note,
                    prompt_version = excluded.prompt_version,
                    model_name = excluded.model_name,
                    verifier_version = excluded.verifier_version
                WHERE extractions.user_override = 0 OR excluded.user_override = 1
                """,
                (
                    str(uuid.uuid4()),
                    paper_id,
                    extraction.field_name,
                    extraction.value,
                    extraction.evidence_quote,
                    extraction.page,
                    extraction.confidence,
                    extraction.source_section,
                    1 if extraction.verified else 0,
                    1 if extraction.user_override else 0,
                    extraction.generation_mode,
                    extraction.verification_note,
                    extraction.prompt_version,
                    extraction.model_name,
                    extraction.verifier_version,
                ),
            )

    def get_extractions(self, paper_id: str) -> Dict[str, Dict[str, Any]]:
        """Returns all structured extractions for a paper mapped by field_name."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM extractions WHERE paper_id = ?",
                (paper_id,),
            )
            results = {}
            for row in cursor.fetchall():
                data = dict(row)
                data["verified"] = bool(data["verified"])
                data["user_override"] = bool(data["user_override"])
                results[data["field_name"]] = data
            return results

    def update_user_override(
        self, paper_id: str, field_name: str, new_value: str, page_number: int
    ) -> None:
        """Saves a manual researcher edit as a verified user override."""
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE extractions SET
                    value = ?,
                    page_number = ?,
                    verified = 1,
                    user_override = 1
                WHERE paper_id = ? AND field_name = ?
                """,
                (new_value, page_number, paper_id, field_name),
            )

    # -----------------------------------------------------------------------
    # Keywords Operations
    # -----------------------------------------------------------------------

    def insert_keywords(self, paper_id: str, keywords_list: List[Dict[str, Any]]) -> None:
        """Inserts extracted keywords and concept rankings for a paper."""
        records = [
            (
                str(uuid.uuid4()),
                paper_id,
                k["keyword"],
                float(k["score"]),
                k.get("method", "merged"),
            )
            for k in keywords_list
        ]
        with self.get_connection() as conn:
            conn.executemany(
                "INSERT INTO keywords (id, paper_id, keyword, score, method) VALUES (?, ?, ?, ?, ?)",
                records,
            )

    def get_keywords(self, paper_id: str) -> List[Dict[str, Any]]:
        """Retrieves scored keywords for a given paper."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT keyword, score, method FROM keywords WHERE paper_id = ? ORDER BY score DESC",
                (paper_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_collection_keywords(self, collection_id: str) -> List[Dict[str, Any]]:
        """Returns all keywords across an entire collection for trend analysis."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT k.keyword, k.score, p.title as paper_title, p.year as paper_year
                FROM keywords k
                JOIN papers p ON k.paper_id = p.id
                WHERE p.collection_id = ?
                """,
                (collection_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    # -----------------------------------------------------------------------
    # Results Tables Operations
    # -----------------------------------------------------------------------

    def insert_results_table(
        self, paper_id: str, page_number: int, table_index: int, table_json: str
    ) -> None:
        """Stores an extracted results table JSON."""
        table_id = str(uuid.uuid4())
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO results_tables (id, paper_id, page_number, table_index, table_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (table_id, paper_id, page_number, table_index, table_json),
            )

    def get_results_tables(self, paper_id: str) -> List[Dict[str, Any]]:
        """Fetches all extracted results tables for a paper."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM results_tables WHERE paper_id = ? ORDER BY page_number, table_index ASC",
                (paper_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def reextract_tables_for_paper(self, paper_id: str) -> List[Dict[str, Any]]:
        """
        Re-extracts or re-normalizes tables for a specific paper.
        If the source PDF file is available on disk, runs the full extract_tables_from_pdf pipeline
        (filtering, caption linking, classification, normalization) and replaces old records.
        If the source PDF is not found, updates existing stored records in results_tables via normalize_table_dict.
        """
        paper = self.get_paper(paper_id)
        if not paper:
            logger.warning(f"Cannot re-extract tables: Paper {paper_id} not found in database.")
            return []

        pdf_path = paper.get("file_path")
        if pdf_path and os.path.exists(pdf_path):
            logger.info(f"Re-extracting tables from source PDF {pdf_path} for paper {paper_id}")
            with self.get_connection() as conn:
                conn.execute("DELETE FROM results_tables WHERE paper_id = ?", (paper_id,))
            from modules.results_tables import extract_tables_from_pdf
            return extract_tables_from_pdf(pdf_path, paper_id, db=self)
        else:
            logger.info(f"Source PDF for paper {paper_id} not found on disk; re-normalizing existing table records")
            from modules.results_tables import normalize_table_dict
            tables = self.get_results_tables(paper_id)
            updated = []
            with self.get_connection() as conn:
                for r in tables:
                    rid = r["id"]
                    try:
                        data = json.loads(r["table_json"])
                        if isinstance(data, dict):
                            data["paper_id"] = paper_id
                            norm = normalize_table_dict(data)
                            conn.execute(
                                "UPDATE results_tables SET table_json = ? WHERE id = ?",
                                (json.dumps(norm), rid),
                            )
                            updated.append(norm)
                    except Exception as e:
                        logger.warning(f"Error re-normalizing table {rid}: {e}")
            return updated

    def reextract_all_tables(self, collection_id: Optional[str] = None) -> Dict[str, int]:
        """
        Iterates over all papers in a collection (or entire database) and re-extracts/re-normalizes tables.
        Returns aggregate counts of processed papers and extracted tables.
        """
        with self.get_connection() as conn:
            if collection_id:
                cur = conn.execute("SELECT id FROM papers WHERE collection_id = ?", (collection_id,))
            else:
                cur = conn.execute("SELECT id FROM papers")
            pids = [row[0] for row in cur.fetchall()]

        total_tables = 0
        for pid in pids:
            tables = self.reextract_tables_for_paper(pid)
            total_tables += len(tables)

        logger.info(f"Re-extracted tables for {len(pids)} papers (total {total_tables} tables).")
        return {"papers_count": len(pids), "tables_count": total_tables}

    # -----------------------------------------------------------------------
    # Chat History Operations
    # -----------------------------------------------------------------------

    def create_chat_session(self, collection_id: str, title: str = "New Research Chat") -> str:
        """Creates a new conversational chat session in a collection."""
        session_id = str(uuid.uuid4())
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, collection_id, title) VALUES (?, ?, ?)",
                (session_id, collection_id, title),
            )
        return session_id

    def list_chat_sessions(self, collection_id: str) -> List[Dict[str, Any]]:
        """Lists chat sessions in a collection ordered by recency."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM chat_sessions WHERE collection_id = ? ORDER BY created_at DESC",
                (collection_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def insert_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        verification: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Appends a user or assistant message with citation metadata to a session."""
        message_id = str(uuid.uuid4())
        cit_str = json.dumps(citations) if citations else None
        ver_str = json.dumps(verification) if verification else None
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (id, session_id, role, content, citations_json, verification_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (message_id, session_id, role, content, cit_str, ver_str),
            )
        return message_id

    def get_chat_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """Fetches all messages in chronological order for a session."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            )
            messages = []
            for row in cursor.fetchall():
                data = dict(row)
                if data["citations_json"]:
                    data["citations"] = json.loads(data["citations_json"])
                else:
                    data["citations"] = []
                if data["verification_json"]:
                    data["verification"] = json.loads(data["verification_json"])
                else:
                    data["verification"] = None
                messages.append(data)
            return messages

    # -----------------------------------------------------------------------
    # Reports & Exports Operations
    # -----------------------------------------------------------------------

    def save_report(
        self,
        collection_id: str,
        report_type: str,
        title: str,
        content_markdown: str,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persists a generated literature review, comparison matrix, or gap report."""
        report_id = str(uuid.uuid4())
        meta_str = json.dumps(metadata_json) if metadata_json else None
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO reports (id, collection_id, report_type, title, content_markdown, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (report_id, collection_id, report_type, title, content_markdown, meta_str),
            )
        return report_id

    def list_reports(self, collection_id: str) -> List[Dict[str, Any]]:
        """Lists all reports saved for a collection."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM reports WHERE collection_id = ? ORDER BY created_at DESC",
                (collection_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    # -----------------------------------------------------------------------
    # LLM Cache Operations
    # -----------------------------------------------------------------------

    def get_cached_llm_response(self, prompt_hash: str) -> Optional[str]:
        """Retrieves a cached LLM response by prompt SHA-256 hash."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT response_text FROM llm_cache WHERE prompt_hash = ?",
                (prompt_hash,),
            )
            row = cursor.fetchone()
            return row["response_text"] if row else None

    def cache_llm_response(self, prompt_hash: str, response_text: str, model_name: str) -> None:
        """Caches an LLM generation result to avoid redundant API queries."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (prompt_hash, response_text, model_name)
                VALUES (?, ?, ?)
                """,
                (prompt_hash, response_text, model_name),
            )


# Alias for readability
DatabaseManager = DBManager

