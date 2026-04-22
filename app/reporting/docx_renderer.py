# app/reporting/docx_renderer.py
from docx import Document
from docx.shared import Pt, RGBColor
import re


class DOCXRenderer:
    def render(self, filled_text: str, output_path: str):
        doc = Document()
        lines = filled_text.split("\n")

        for line in lines:
            line = line.strip()
            if not line:
                doc.add_paragraph()
                continue

            if line.startswith("# "):
                doc.add_heading(line[2:], level=1)
            elif line.startswith("## "):
                doc.add_heading(line[3:], level=2)
            elif line.startswith("### "):
                doc.add_heading(line[4:], level=3)
            elif line.startswith("[DATA NOT FOUND]"):
                p = doc.add_paragraph(line)
                p.runs[0].font.color.rgb = RGBColor(0xFF, 0x00, 0x00)
            else:
                # Replace [SOURCE_N] markers with footnote-style superscripts
                p = doc.add_paragraph()
                self._add_cited_run(p, line)

        doc.save(output_path)

    def _add_cited_run(self, para, text: str):
        parts = re.split(r'(\[SOURCE_\d+\])', text)
        for part in parts:
            run = para.add_run(part)
            if re.match(r'\[SOURCE_\d+\]', part):
                run.font.superscript = True
                run.font.size = Pt(8)
