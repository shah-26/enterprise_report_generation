# app/chunking/section_chunker.py
from app.models.schemas import ParsedElement, Chunk, ElementType
import tiktoken
import uuid

enc = tiktoken.get_encoding("cl100k_base")


class SectionChunker:
    def __init__(self, max_tokens: int = 512, overlap_sentences: int = 2):
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences

    def chunk(self, elements: list[ParsedElement]) -> list[Chunk]:
        # Group elements by section first
        sections: dict[str, list[ParsedElement]] = {}
        for el in elements:
            sections.setdefault(el.section or "unknown", []).append(el)

        chunks = []
        for section, els in sections.items():
            chunks.extend(self._chunk_section(section, els))
        return chunks

    def _chunk_section(self, section: str, els: list[ParsedElement]) -> list[Chunk]:
        chunks = []
        buffer: list[str] = []
        buf_tokens = 0
        page_start = els[0].page if els else 0
        page_end = page_start

        for el in els:
            # Tables are always their own chunk (never split)
            if el.type == ElementType.TABLE:
                if buffer:
                    chunks.append(self._make_chunk(
                        buffer, section, el.doc_id, page_start, page_end))
                    buffer, buf_tokens = [], 0
                chunks.append(self._make_chunk(
                    [el.text], section, el.doc_id, el.page, el.page))
                continue

            el_tokens = len(enc.encode(el.text))

            if buf_tokens + el_tokens > self.max_tokens and buffer:
                chunks.append(self._make_chunk(buffer, section,
                              el.doc_id, page_start, page_end))
                # Overlap: carry last N sentences forward
                overlap = self._get_overlap(buffer)
                buffer, buf_tokens = overlap, len(
                    enc.encode(" ".join(overlap)))
                page_start = el.page

            buffer.append(el.text)
            buf_tokens += el_tokens
            page_end = el.page

        if buffer:
            chunks.append(self._make_chunk(buffer, section,
                          els[0].doc_id, page_start, page_end))

        return chunks

    def _make_chunk(self, texts, section, doc_id, p_start, p_end) -> Chunk:
        text = " ".join(texts)
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            doc_id=doc_id,
            text=text,
            page_start=p_start or 0,
            page_end=p_end or 0,
            section=section,
            tokens=len(enc.encode(text)),
        )

    def _get_overlap(self, buffer: list[str]) -> list[str]:
        # Return last N sentences from the buffer
        import re
        all_text = " ".join(buffer)
        sentences = re.split(r'(?<=[.!?])\s+', all_text)
        return sentences[-self.overlap_sentences:] if len(sentences) >= self.overlap_sentences else sentences
