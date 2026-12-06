"""Document ingestion pipeline ported from ResearchMind:
SHA-256 deduplicate -> parse (+ Gemini Vision OCR & PyMuPDF tables) -> section-aware chunking
-> Gemini embeddings -> bibliographic metadata -> initial structured components & keywords."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from .analysis import extract_paper_components, extract_paper_keywords
from .chunker import chunk_pages
from .config import PAPERS_DIR, Settings, get_settings
from .db import DBManager
from .gemini import get_gemini_client
from .parser import guess_metadata, parse_file

logger = logging.getLogger("researchmind.ingest")


def process_single_pdf(
    file_bytes: bytes,
    filename: str,
    collection_id: str,
    db: DBManager | None = None,
    cfg: Settings | None = None,
) -> tuple[bool, str]:
    """Ingest a document into the workspace database and indexes."""
    db_mgr = db or DBManager()
    settings = cfg or get_settings()

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = db_mgr.get_paper_by_hash(collection_id, file_hash)
    if existing and existing.get("status") == "ready":
        return False, f"Paper '{filename}' already exists in this workspace (Duplicate SHA-256)."

    safe_name = re.sub(r"[^\w.\-]+", "_", filename)
    save_dir = Path(PAPERS_DIR) / collection_id
    save_dir.mkdir(parents=True, exist_ok=True)
    dest_path = save_dir / f"{file_hash[:12]}_{safe_name}"
    dest_path.write_bytes(file_bytes)

    paper_id = existing["id"] if existing else db_mgr.insert_paper(
        collection_id=collection_id,
        file_hash=file_hash,
        filename=filename,
        file_path=str(dest_path),
        title=Path(filename).stem,
    )
    db_mgr.update_paper_status(paper_id, "processing", "Parsing layout and extracting text...")

    try:
        gem = get_gemini_client(settings)
        ocr_cb = gem.ocr_image if gem else None
        pages_dict, raw_meta, tables, scan_report = parse_file(dest_path, ocr=ocr_cb)

        total_text = sum(len(t.strip()) for t in pages_dict.values())
        if total_text < 30:
            db_mgr.update_paper_status(paper_id, "failed", "No extractable text found in document.")
            return False, f"Failed to extract text from '{filename}'."

        ocr_set = set(raw_meta.get("ocr_pages") or [])
        db_mgr.insert_pages(
            paper_id,
            [
                {"page_number": pno, "text": pages_dict[pno], "is_ocr": pno in ocr_set}
                for pno in sorted(pages_dict)
            ],
        )

        db_mgr.delete_results_tables(paper_id)
        for tab in tables:
            db_mgr.insert_results_table(
                paper_id=paper_id,
                page_number=int(tab.get("page_number", 1)),
                table_index=int(tab.get("table_index", 1)),
                table_json=json.dumps(tab),
            )

        chunks = chunk_pages(
            pages_dict,
            paper_id=paper_id,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        embeddings = None
        if gem and chunks:
            try:
                embeddings = gem.embed([c["text"] for c in chunks])
            except Exception as emb_err:
                logger.warning("Gemini embedding skipped for %s: %s", filename, emb_err)

        db_mgr.insert_chunks(chunks, embeddings=embeddings, collection_id=collection_id)

        info = guess_metadata(pages_dict, raw_meta, filename)
        db_mgr.update_paper_metadata(
            paper_id=paper_id,
            title=info["title"],
            authors=info["authors"],
            year=info["year"],
            doi=info["doi"],
            n_pages=info["num_pages"],
            metadata_json={"scan_report": scan_report},
        )

        # Populate initial keywords & components so analysis tabs work right away
        extract_paper_keywords(paper_id, db=db_mgr, top_n=12)
        extract_paper_components(paper_id, db=db_mgr, force_refresh=False)

        db_mgr.update_paper_status(paper_id, "ready", f"Indexed {len(chunks)} chunks.")
        return True, f"Successfully processed '{filename}' ({info['num_pages']} pages, {len(chunks)} chunks)."
    except Exception as exc:  # noqa: BLE001
        logger.error("Error ingesting %s: %s", filename, exc, exc_info=True)
        db_mgr.update_paper_status(paper_id, "failed", str(exc)[:400])
        return False, f"Error processing '{filename}': {exc}"
