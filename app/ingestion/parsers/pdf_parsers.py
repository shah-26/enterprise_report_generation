# app/ingestion/parsers/pdf_parser.py
import pdfplumber
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Table, Title, NarrativeText
from app.models.schemas import ParsedElement, ElementType
import uuid
import re


class PDFParser:
    def parse(self, path: str, doc_id: str) -> list[ParsedElement]:
        elements = []

        # Use unstructured for layout-aware extraction
        raw = partition_pdf(
            filename=path,
            strategy="hi_res",            # uses detectron2 for layout
            infer_table_structure=True,
            include_page_breaks=True,
        )

        current_section = "Preamble"
        current_page = 1

        for el in raw:
            coords_dict = None
            if hasattr(el.metadata, "coordinates") and el.metadata.coordinates:
                coords_dict = el.metadata.coordinates.to_dict()

            if hasattr(el.metadata, "page_number"):
                current_page = el.metadata.page_number

            if isinstance(el, Title):
                current_section = el.text.strip()
                etype = ElementType.HEADING
            elif isinstance(el, Table):
                etype = ElementType.TABLE
            else:
                etype = ElementType.TEXT

            elements.append(ParsedElement(
                element_id=str(uuid.uuid4()),
                doc_id=doc_id,
                type=etype,
                text=el.text.strip(),
                page=current_page,
                section=current_section,
                metadata={
                    "coordinates": coords_dict if coords_dict else None,
                    "filename": path,
                }
            ))

        return [e for e in elements if e.text]   # drop empty


# parser = PDFParser()
# elements = parser.parse(
#     path="/mnt/c/Users/SHAHBAZ/Downloads/FDA_Deficiency_Letter_Sample.pdf", doc_id="doc1")
# for el in elements:
#     print(f"{el.type}: {el.text[:100]}...")
