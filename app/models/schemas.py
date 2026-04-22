# app/models/schemas.py
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class ElementType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    HEADING = "heading"
    LIST_ITEM = "list_item"


class ParsedElement(BaseModel):
    element_id: str
    doc_id:     str
    type:       ElementType
    text:       str                      # always serialised to text
    page:       Optional[int] = None
    section:    Optional[str] = None    # "3.2 Clinical Results"
    subsection: Optional[str] = None
    metadata:   dict = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id:   str
    doc_id:     str
    text:       str
    page_start: int
    page_end:   int
    section:    str
    tokens:     int
    embedding:  Optional[list[float]] = None


class RetrievedChunk(BaseModel):
    chunk:       Chunk
    dense_score: float
    sparse_score: float
    fused_score: float
    rerank_score: Optional[float] = None


class QuestionAnswer(BaseModel):
    question_id:   str
    question_text: str
    answer:        str
    citations:     list[dict]           # [{doc_id, page, section, excerpt}]
    confidence:    float                # 0.0 – 1.0
    not_found:     bool = False
