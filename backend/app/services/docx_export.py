"""Server-side DOCX generator for structured academic study notes using python-docx."""

import io
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


def _add_highlighted_runs(paragraph, text: str, base_color: RGBColor = RGBColor(30, 41, 59)) -> None:
    """Parse **keyword** markers into bold accent-colored runs inside a DOCX paragraph."""
    parts = re.split(r"(\*\*[^*]+\*\*)", text or "")
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
            run.font.color.rgb = RGBColor(55, 48, 163)  # Indigo highlight
        else:
            run = paragraph.add_run(part)
            run.font.color.rgb = base_color


def _add_section_heading(doc: Document, title: str) -> None:
    """Add a styled academic section heading with bottom spacing."""
    heading = doc.add_heading(title, level=1)
    heading.paragraph_format.space_before = Pt(14)
    heading.paragraph_format.space_after = Pt(5)
    for run in heading.runs:
        run.font.name = "Calibri"
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = RGBColor(30, 58, 138)


def _add_subheading(doc: Document, title: str) -> None:
    """Add a styled subheading."""
    sub = doc.add_heading(title, level=2)
    sub.paragraph_format.space_before = Pt(8)
    sub.paragraph_format.space_after = Pt(3)
    for run in sub.runs:
        run.font.name = "Calibri"
        run.font.size = Pt(11.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(51, 65, 85)


def generate_study_notes_docx(
    video_id: str,
    title: Optional[str],
    detected_categories: List[str],
    notes: Dict[str, Any],
) -> bytes:
    """Generate a professionally formatted .docx Word document from study notes."""
    doc = Document()

    # Configure page margins & default font
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.paragraph_format.line_spacing = 1.25
    normal_style.paragraph_format.space_after = Pt(5)

    # Title Banner
    topic_name = notes.get("topic_name") or title or "Academic Study Notes"
    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_para.paragraph_format.space_after = Pt(4)
    title_run = title_para.add_run(topic_name)
    title_run.bold = True
    title_run.font.size = Pt(20)
    title_run.font.color.rgb = RGBColor(15, 23, 42)

    # Metadata block
    cats = ", ".join(detected_categories) if detected_categories else "Educational Content"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta_para = doc.add_paragraph()
    meta_para.paragraph_format.space_after = Pt(10)
    meta_run = meta_para.add_run(
        f"Academic Study Notes • Categories: {cats}\n"
        f"Source: https://www.youtube.com/watch?v={video_id}\n"
        f"Generated on {now_str} using LaMini-Flan-T5"
    )
    meta_run.font.size = Pt(9.5)
    meta_run.font.color.rgb = RGBColor(100, 116, 139)

    sec_num = 1

    # 1. Introduction
    if notes.get("introduction"):
        _add_section_heading(doc, f"{sec_num}. Introduction")
        p = doc.add_paragraph()
        _add_highlighted_runs(p, notes["introduction"])
        sec_num += 1

    # 2. Important Concepts
    if notes.get("important_concepts"):
        _add_section_heading(doc, f"{sec_num}. Important Concepts")
        for idx, item in enumerate(notes["important_concepts"], start=1):
            _add_subheading(doc, f"{idx}. {item.get('heading', '')}")
            p = doc.add_paragraph()
            _add_highlighted_runs(p, item.get("explanation", ""))
        sec_num += 1

    # 3. Definitions
    if notes.get("definitions"):
        _add_section_heading(doc, f"{sec_num}. Definitions")
        for d in notes["definitions"]:
            p = doc.add_paragraph(style="List Bullet")
            term_run = p.add_run(f"{d.get('term', '')}: ")
            term_run.bold = True
            term_run.font.color.rgb = RGBColor(15, 23, 42)
            _add_highlighted_runs(p, d.get("definition", ""))
        sec_num += 1

    # 4. Key Points
    if notes.get("key_points"):
        _add_section_heading(doc, f"{sec_num}. Key Points")
        for pt in notes["key_points"]:
            p = doc.add_paragraph(style="List Number")
            _add_highlighted_runs(p, pt)
        sec_num += 1

    # 5. Detailed Explanations
    if notes.get("detailed_explanations"):
        _add_section_heading(doc, f"{sec_num}. Detailed Explanations")
        for item in notes["detailed_explanations"]:
            _add_subheading(doc, item.get("section_title", ""))
            p = doc.add_paragraph()
            _add_highlighted_runs(p, item.get("content", ""))
        sec_num += 1

    # 6. Examples
    if notes.get("examples"):
        _add_section_heading(doc, f"{sec_num}. Examples")
        for ex in notes["examples"]:
            p = doc.add_paragraph(style="List Number")
            _add_highlighted_runs(p, ex)
        sec_num += 1

    # 7. Important Formulas
    if notes.get("important_formulas"):
        _add_section_heading(doc, f"{sec_num}. Important Formulas")
        for f in notes["important_formulas"]:
            p = doc.add_paragraph(style="List Bullet")
            f_run = p.add_run(f"{f.get('formula', '')} — ")
            f_run.bold = True
            f_run.font.name = "Consolas"
            f_run.font.color.rgb = RGBColor(133, 77, 14)
            _add_highlighted_runs(p, f.get("explanation", ""))
        sec_num += 1

    # 8. Advantages and Disadvantages
    adv_dis = notes.get("advantages_and_disadvantages") or {}
    if adv_dis.get("advantages") or adv_dis.get("disadvantages"):
        _add_section_heading(doc, f"{sec_num}. Advantages and Disadvantages")
        if adv_dis.get("advantages"):
            _add_subheading(doc, "Advantages")
            for a in adv_dis["advantages"]:
                p = doc.add_paragraph(style="List Bullet")
                _add_highlighted_runs(p, a)
        if adv_dis.get("disadvantages"):
            _add_subheading(doc, "Disadvantages / Limitations")
            for d in adv_dis["disadvantages"]:
                p = doc.add_paragraph(style="List Bullet")
                _add_highlighted_runs(p, d)
        sec_num += 1

    # 9. Important Technical Terms
    if notes.get("important_technical_terms"):
        _add_section_heading(doc, f"{sec_num}. Important Technical Terms")
        for t in notes["important_technical_terms"]:
            p = doc.add_paragraph(style="List Bullet")
            t_run = p.add_run(f"{t.get('term', '')}: ")
            t_run.bold = True
            t_run.font.color.rgb = RGBColor(55, 48, 163)
            _add_highlighted_runs(p, t.get("context", ""))
        sec_num += 1

    # 10. Summary
    if notes.get("summary"):
        _add_section_heading(doc, f"{sec_num}. Summary")
        p = doc.add_paragraph()
        _add_highlighted_runs(p, notes["summary"])
        sec_num += 1

    # 11. Important Points to Remember
    if notes.get("important_points_to_remember"):
        _add_section_heading(doc, f"{sec_num}. Important Points to Remember")
        for r in notes["important_points_to_remember"]:
            p = doc.add_paragraph(style="List Bullet")
            _add_highlighted_runs(p, r)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()
