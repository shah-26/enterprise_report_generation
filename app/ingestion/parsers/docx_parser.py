# app/ingestion/parsers/docx_parser.py
from docx import Document
from docx.oxml.ns import qn
from app.models.schemas import ParsedElement, ElementType
import uuid


class DOCXParser:
    HEADING_STYLES = {"Heading 1", "Heading 2", "Heading 3", "Title"}

    def parse(self, path: str, doc_id: str) -> list[ParsedElement]:
        doc = Document(path)
        elements = []
        current_section = "Preamble"
        page = 1

        for para in doc.paragraphs:
            if not para.text.strip():
                continue
            if para.style.name in self.HEADING_STYLES:
                current_section = para.text.strip()
                etype = ElementType.HEADING
            else:
                etype = ElementType.TEXT

            # Detect page breaks from XML runs
            if para._p.xpath('.//w:lastRenderedPageBreak', namespaces=para._p.nsmap):
                page += 1

            elements.append(ParsedElement(
                element_id=str(uuid.uuid4()),
                doc_id=doc_id,
                type=etype,
                text=para.text.strip(),
                page=page,
                section=current_section,
            ))

        # Tables
        for table in doc.tables:
            md = self._table_to_markdown(table)
            elements.append(ParsedElement(
                element_id=str(uuid.uuid4()),
                doc_id=doc_id,
                type=ElementType.TABLE,
                text=md,
                page=page,
                section=current_section,
            ))

        return elements

    def _table_to_markdown(self, table) -> str:
        rows = [[cell.text.strip() for cell in row.cells]
                for row in table.rows]
        if not rows:
            return ""
        header = "| " + " | ".join(rows[0]) + " |"
        divider = "| " + " | ".join(["---"] * len(rows[0])) + " |"
        body = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
        return "\n".join([header, divider, body])
