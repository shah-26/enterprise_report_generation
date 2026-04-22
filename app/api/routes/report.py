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


SECTION_FILL_PROMPT = """\
You are a regulatory/technical report writer.
Using ONLY the pre-answered questions and citations below, write the text for the
report section titled: "{section_title}"

Rules:
1. Do not introduce any new information.
2. Synthesise the answers into coherent professional prose.
3. Preserve all citation markers exactly as they appear: [SOURCE_N].
4. If any answer contains INSUFFICIENT_CONTEXT, write: "[See section {section_title} — data unavailable]"
5. Match the formal register of the source documents.
6. Max length: {max_words} words.

Pre-answered QAs for this section:
{qas_block}

Section text:"""
