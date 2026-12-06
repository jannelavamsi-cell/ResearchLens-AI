"""Pydantic v2 data schemas for ResearchMind / ResearchLens AI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PageSchema(BaseModel):
    """Extracted single page from a document."""

    page_number: int = Field(..., description="1-indexed physical page number")
    text: str = Field(..., description="Extracted page text")
    is_ocr: bool = Field(default=False, description="Whether page was transcribed via OCR")


class SectionSpan(BaseModel):
    """Recognized section span within a paper."""

    section_name: str
    page_start: int
    page_end: int


class ChunkSchema(BaseModel):
    """Section-bounded text chunk for indexing and retrieval."""

    id: str
    paper_id: str
    chunk_index: int
    page_start: int
    page_end: int
    section_name: str
    text: str
    token_count: int


class PaperMetadata(BaseModel):
    """Bibliographic metadata for a research paper."""

    title: Optional[str] = "Untitled Paper"
    authors: Optional[str] = "Unknown Authors"
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    abstract: Optional[str] = None


class PaperSchema(BaseModel):
    """Research paper record."""

    id: str
    collection_id: str
    file_hash: str
    filename: str
    file_path: str
    title: Optional[str] = None
    authors: Optional[str] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    n_pages: int = 0
    status: str = "queued"
    status_message: Optional[str] = None
    metadata_json: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None


class ExtractedField(BaseModel):
    """Grounded structured research component with page citation and evidence quote."""

    field_name: str
    value: str
    evidence_quote: str = ""
    page: int = 1
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_section: Optional[str] = None
    verified: bool = False
    user_override: bool = False


class SearchResult(BaseModel):
    """Retrieved passage with citation metadata and fusion scores."""

    chunk_id: str
    paper_id: str
    paper_title: str
    section_name: str
    page_start: int
    page_end: int
    text: str
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class Citation(BaseModel):
    """Verifiable page-level citation in a RAG answer."""

    paper_id: str
    paper_title: str
    page_number: int
    section_name: str = "General"
    snippet: str = ""


class ClaimVerification(BaseModel):
    """Verification result for a sentence/claim in a generated answer."""

    claim_text: str
    citation: Optional[str] = None
    is_supported: bool = False
    support_level: str = "unsupported"
    evidence_snippet: Optional[str] = None
    reason: Optional[str] = None


class RAGResponse(BaseModel):
    """Complete grounded RAG answer with citations and claim verification."""

    query: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    verifications: List[ClaimVerification] = Field(default_factory=list)
    overall_support_score: float = Field(default=1.0, ge=0.0, le=1.0)
    insufficient_evidence: bool = False


class ComparabilityWarning(BaseModel):
    """Warning when compared papers evaluate on different datasets/metrics."""

    has_warning: bool = False
    reasons: List[str] = Field(default_factory=list)
    message: str = ""


class ComparisonCell(BaseModel):
    """Single cell in cross-paper comparison matrix."""

    paper_id: str
    field_name: str
    value: str
    evidence_quote: str = ""
    page: int = 1
    verified: bool = False


class LiteratureReviewDraft(BaseModel):
    """Structured academic literature review draft."""

    title: str
    introduction: str
    thematic_synthesis: Dict[str, str] = Field(default_factory=dict)
    methodological_comparison: str
    research_gaps: str
    conclusion: str
    references: List[str] = Field(default_factory=list)
    disclaimer: str = (
        "AI-generated draft. Verify against the original papers and add proper "
        "academic referencing before submission."
    )


class ResearchGapItem(BaseModel):
    """Grounded research gap item mined from author limitations and future work."""

    gap_statement: str
    supporting_papers: List[Dict[str, Any]] = Field(default_factory=list)
    frequency_count: int = 1
    suggested_direction: str = ""
    rationale: str = ""


class CanonicalTable(BaseModel):
    """Extracted table representation."""

    page_number: int
    table_index: int = 1
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    row_count: int = 0
    col_count: int = 0
    caption: str = ""
    is_results_table: bool = False
    paper_id: Optional[str] = None
    id: Optional[str] = None
