"""Server-side PDF report generator using headless Chrome/Edge for crisp multi-script Unicode rendering."""

import base64
import html
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
]


def _find_browser_executable() -> Optional[str]:
    """Locate Chrome, Chromium, or Edge executable for headless PDF generation."""
    for name in ("chromium", "chromium-browser", "google-chrome", "msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    for path in _BROWSER_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def _fetch_thumbnail_data_uri(video_id: str) -> str:
    """Fetch YouTube thumbnail and encode as base64 data URI for offline-safe PDF embedding."""
    if not video_id:
        return ""
    for quality in ("hqdefault.jpg", "mqdefault.jpg"):
        url = f"https://img.youtube.com/vi/{video_id}/{quality}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if resp.status == 200:
                    encoded = base64.b64encode(resp.read()).decode("ascii")
                    return f"data:image/jpeg;base64,{encoded}"
        except Exception:
            continue
    return ""


def _build_report_html(
    video_id: str,
    title: Optional[str],
    summary: str,
    bullet_points: List[str],
    language_name: str,
    transcript_words: int,
    summary_words: int,
    processing_time_sec: float,
    thumb_data_uri: str,
) -> str:
    """Build clean A4 HTML document containing the full video summary and key takeaways."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    safe_title = html.escape(title or "YouTube Video Summary")
    safe_vid = html.escape(video_id or "")
    safe_lang = html.escape(language_name or "English")
    safe_summary = html.escape(summary or "")

    pct = (
        max(0, round((1 - (summary_words / max(1, transcript_words))) * 100))
        if transcript_words > 0
        else 0
    )

    bullets_html = "".join(
        f"""
        <div class="bullet-card">
          <span class="bullet-num">{idx}.</span>
          <span class="bullet-text">{html.escape(pt)}</span>
        </div>
        """
        for idx, pt in enumerate(bullet_points or [], start=1)
    )

    thumb_html = (
        f'<img class="thumb" src="{thumb_data_uri}" alt="Video thumbnail" />'
        if thumb_data_uri
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{safe_title} - Summary</title>
  <style>
    @page {{
      size: A4;
      margin: 16mm 16mm 16mm 16mm;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background: #ffffff;
      color: #0f172a;
      font-family: "Segoe UI", "Nirmala UI", "Tunga", "Meiryo", "Arial Unicode MS", sans-serif;
      line-height: 1.65;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 2px solid #e2e8f0;
      padding-bottom: 12px;
      margin-bottom: 18px;
    }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      background: #eef2ff;
      color: #4338ca;
      border: 1px solid #c7d2fe;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .meta-sub {{
      font-size: 11px;
      color: #64748b;
      margin-top: 5px;
    }}
    .lang-box {{
      text-align: right;
    }}
    .lang-name {{
      font-size: 12px;
      font-weight: 700;
      color: #4f46e5;
    }}
    .video-card {{
      display: flex;
      gap: 16px;
      align-items: center;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 12px;
      margin-bottom: 18px;
    }}
    .thumb {{
      width: 160px;
      height: 90px;
      object-fit: cover;
      border-radius: 8px;
      border: 1px solid #cbd5e1;
      flex-shrink: 0;
    }}
    .video-title {{
      font-size: 16px;
      font-weight: 700;
      color: #0f172a;
      margin: 0 0 6px 0;
      line-height: 1.35;
    }}
    .video-url {{
      font-size: 11px;
      color: #4f46e5;
      word-break: break-all;
    }}
    .stats-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 20px;
    }}
    .stat-box {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 10px;
      text-align: center;
    }}
    .stat-label {{
      font-size: 10px;
      text-transform: uppercase;
      color: #64748b;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .stat-val {{
      font-size: 15px;
      font-weight: 800;
      color: #0f172a;
      margin-top: 2px;
    }}
    h2 {{
      font-size: 13px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #334155;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 5px;
      margin: 0 0 10px 0;
    }}
    .summary-text {{
      font-size: 13.5px;
      line-height: 1.75;
      color: #1e293b;
      margin: 0 0 20px 0;
      white-space: pre-wrap;
    }}
    .bullet-card {{
      display: flex;
      gap: 8px;
      align-items: flex-start;
      padding: 9px 12px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-left: 3px solid #4f46e5;
      border-radius: 6px;
      margin-bottom: 8px;
      page-break-inside: avoid;
    }}
    .bullet-num {{
      font-weight: 700;
      color: #4f46e5;
      font-size: 13px;
      min-width: 18px;
    }}
    .bullet-text {{
      font-size: 13px;
      line-height: 1.6;
      color: #1e293b;
    }}
    .footer {{
      border-top: 1px solid #e2e8f0;
      margin-top: 18px;
      padding-top: 10px;
      font-size: 10.5px;
      color: #94a3b8;
      display: flex;
      justify-content: space-between;
    }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <span class="badge">YouTube AI Summary Report</span>
      <div class="meta-sub">Generated on {html.escape(now_str)}</div>
    </div>
    <div class="lang-box">
      <div class="lang-name">Language: {safe_lang}</div>
      <div class="meta-sub">Model: LaMini-Flan-T5</div>
    </div>
  </div>

  <div class="video-card">
    {thumb_html}
    <div>
      <h1 class="video-title">{safe_title}</h1>
      <div class="video-url">https://www.youtube.com/watch?v={safe_vid}</div>
    </div>
  </div>

  <div class="stats-grid">
    <div class="stat-box">
      <div class="stat-label">Transcript</div>
      <div class="stat-val">{transcript_words:,} words</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Summary</div>
      <div class="stat-val" style="color:#4f46e5;">{summary_words:,} words</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Compression</div>
      <div class="stat-val" style="color:#059669;">{pct}% reduced</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Speed</div>
      <div class="stat-val" style="color:#d97706;">{processing_time_sec}s</div>
    </div>
  </div>

  <h2>Executive Summary</h2>
  <p class="summary-text">{safe_summary}</p>

  <h2>Key Takeaways</h2>
  <div>{bullets_html}</div>

  <div class="footer">
    <span>YouTube AI Summarizer • LaMini-Flan-T5</span>
    <span>Video ID: {safe_vid}</span>
  </div>
</body>
</html>"""


def _render_html_to_pdf(report_html: str, html_name: str = "report.html", pdf_name: str = "report.pdf") -> bytes:
    """Render an HTML string to an A4 PDF binary via headless Chrome or Edge."""
    browser = _find_browser_executable()
    if not browser:
        raise RuntimeError("No headless Chrome or Edge browser found on this system for PDF export.")

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = os.path.join(tmpdir, html_name)
        pdf_path = os.path.join(tmpdir, pdf_name)
        profile_dir = os.path.join(tmpdir, "browser_profile")

        with open(html_path, "w", encoding="utf-8") as f:
            f.write(report_html)

        file_url = "file:///" + html_path.replace(os.sep, "/")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            file_url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        if result.returncode != 0 or not os.path.exists(pdf_path):
            logger.error("Headless PDF export failed (code=%s): %s", result.returncode, result.stderr)
            raise RuntimeError("Failed to generate PDF document.")

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        if len(pdf_bytes) < 100 or not pdf_bytes.startswith(b"%PDF"):
            raise RuntimeError("Generated PDF output was invalid or empty.")
        return pdf_bytes


def generate_summary_pdf(
    video_id: str,
    title: Optional[str],
    summary: str,
    bullet_points: List[str],
    language_name: str = "English",
    transcript_words: int = 0,
    summary_words: int = 0,
    processing_time_sec: float = 0.0,
) -> bytes:
    """Render summary report HTML to a real A4 PDF binary via headless Chrome or Edge."""
    thumb_uri = _fetch_thumbnail_data_uri(video_id)
    report_html = _build_report_html(
        video_id=video_id,
        title=title,
        summary=summary,
        bullet_points=bullet_points,
        language_name=language_name,
        transcript_words=transcript_words,
        summary_words=summary_words,
        processing_time_sec=processing_time_sec,
        thumb_data_uri=thumb_uri,
    )
    return _render_html_to_pdf(report_html, "summary_report.html", "summary_report.pdf")


def _format_inline_highlights_html(text: str) -> str:
    """Escape HTML and convert **keyword** markers into styled bold spans."""
    escaped = html.escape(text or "")
    return re.sub(r"\*\*(.+?)\*\*", r'<strong class="kw">\1</strong>', escaped)


def _build_study_notes_html(
    video_id: str,
    title: Optional[str],
    detected_categories: List[str],
    notes: Dict[str, Any],
    thumb_data_uri: str,
) -> str:
    """Build clean academic A4 HTML document containing only supported study notes sections."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    topic_name = html.escape(notes.get("topic_name") or title or "Study Notes")
    safe_vid = html.escape(video_id or "")
    cats_html = "".join(
        f'<span class="cat-pill">{html.escape(c)}</span>' for c in (detected_categories or ["Academic"])
    )
    thumb_html = (
        f'<img class="thumb" src="{thumb_data_uri}" alt="Video thumbnail" />'
        if thumb_data_uri
        else ""
    )

    sections_html: List[str] = []
    sec_num = 1

    if notes.get("introduction"):
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Introduction</h2>
          <p class="prose">{_format_inline_highlights_html(notes['introduction'])}</p>
        </div>""")
        sec_num += 1

    if notes.get("important_concepts"):
        cards = "".join(
            f"""<div class="concept-card">
                  <div class="concept-title">{idx}. {html.escape(c.get('heading', ''))}</div>
                  <div class="prose">{_format_inline_highlights_html(c.get('explanation', ''))}</div>
                </div>"""
            for idx, c in enumerate(notes["important_concepts"], start=1)
        )
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Important Concepts</h2>
          {cards}
        </div>""")
        sec_num += 1

    if notes.get("definitions"):
        defs = "".join(
            f"""<li><strong>{html.escape(d.get('term', ''))}:</strong> {_format_inline_highlights_html(d.get('definition', ''))}</li>"""
            for d in notes["definitions"]
        )
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Definitions</h2>
          <ul class="bullet-list">{defs}</ul>
        </div>""")
        sec_num += 1

    if notes.get("key_points"):
        pts = "".join(
            f"""<li>{_format_inline_highlights_html(pt)}</li>"""
            for pt in notes["key_points"]
        )
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Key Points</h2>
          <ol class="num-list">{pts}</ol>
        </div>""")
        sec_num += 1

    if notes.get("detailed_explanations"):
        exps = "".join(
            f"""<div class="sub-block">
                  <h3>{html.escape(item.get('section_title', ''))}</h3>
                  <p class="prose">{_format_inline_highlights_html(item.get('content', ''))}</p>
                </div>"""
            for item in notes["detailed_explanations"]
        )
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Detailed Explanations</h2>
          {exps}
        </div>""")
        sec_num += 1

    if notes.get("examples"):
        exs = "".join(f"<li>{_format_inline_highlights_html(ex)}</li>" for ex in notes["examples"])
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Examples</h2>
          <ol class="num-list">{exs}</ol>
        </div>""")
        sec_num += 1

    if notes.get("important_formulas"):
        forms = "".join(
            f"""<div class="formula-box">
                  <div class="formula-expr">{html.escape(f.get('formula', ''))}</div>
                  <div class="formula-desc">{_format_inline_highlights_html(f.get('explanation', ''))}</div>
                </div>"""
            for f in notes["important_formulas"]
        )
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Important Formulas</h2>
          {forms}
        </div>""")
        sec_num += 1

    adv_dis = notes.get("advantages_and_disadvantages") or {}
    if adv_dis.get("advantages") or adv_dis.get("disadvantages"):
        adv_items = "".join(f"<li>{_format_inline_highlights_html(a)}</li>" for a in adv_dis.get("advantages", []))
        dis_items = "".join(f"<li>{_format_inline_highlights_html(d)}</li>" for d in adv_dis.get("disadvantages", []))
        adv_block = f'<div class="pros-box"><h4>Advantages</h4><ul class="bullet-list">{adv_items}</ul></div>' if adv_items else ""
        dis_block = f'<div class="cons-box"><h4>Disadvantages / Limitations</h4><ul class="bullet-list">{dis_items}</ul></div>' if dis_items else ""
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Advantages and Disadvantages</h2>
          <div class="two-col">{adv_block}{dis_block}</div>
        </div>""")
        sec_num += 1

    if notes.get("important_technical_terms"):
        terms = "".join(
            f"""<li><strong class="kw">{html.escape(t.get('term', ''))}:</strong> {_format_inline_highlights_html(t.get('context', ''))}</li>"""
            for t in notes["important_technical_terms"]
        )
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Important Technical Terms</h2>
          <ul class="bullet-list">{terms}</ul>
        </div>""")
        sec_num += 1

    if notes.get("summary"):
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Summary</h2>
          <div class="summary-box">{_format_inline_highlights_html(notes['summary'])}</div>
        </div>""")
        sec_num += 1

    if notes.get("important_points_to_remember"):
        rem = "".join(f"<li>{_format_inline_highlights_html(r)}</li>" for r in notes["important_points_to_remember"])
        sections_html.append(f"""
        <div class="section">
          <h2>{sec_num}. Important Points to Remember</h2>
          <div class="remember-box"><ul class="bullet-list">{rem}</ul></div>
        </div>""")

    body_sections = "\n".join(sections_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{topic_name} - Study Notes</title>
  <style>
    @page {{ size: A4; margin: 16mm 15mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 0; background: #ffffff; color: #0f172a;
      font-family: "Segoe UI", "Arial Unicode MS", sans-serif; line-height: 1.6; font-size: 12.5px;
    }}
    .header {{
      display: flex; justify-content: space-between; align-items: flex-start;
      border-bottom: 2px solid #cbd5e1; padding-bottom: 10px; margin-bottom: 16px;
    }}
    .badge {{
      display: inline-block; padding: 4px 10px; background: #ecfdf5; color: #047857;
      border: 1px solid #a7f3d0; border-radius: 999px; font-size: 10.5px; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.04em;
    }}
    .meta-sub {{ font-size: 10.5px; color: #64748b; margin-top: 4px; }}
    .cat-pill {{
      display: inline-block; padding: 2px 8px; margin-left: 4px; background: #eef2ff; color: #3730a3;
      border: 1px solid #c7d2fe; border-radius: 6px; font-size: 10px; font-weight: 600;
    }}
    .video-card {{
      display: flex; gap: 14px; align-items: center; background: #f8fafc;
      border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; margin-bottom: 18px;
    }}
    .thumb {{ width: 148px; height: 83px; object-fit: cover; border-radius: 6px; border: 1px solid #cbd5e1; flex-shrink: 0; }}
    .topic-title {{ font-size: 17px; font-weight: 800; color: #0f172a; margin: 0 0 5px 0; line-height: 1.3; }}
    .video-url {{ font-size: 10.5px; color: #4f46e5; word-break: break-all; }}
    .section {{ margin-bottom: 16px; }}
    h2 {{
      font-size: 13.5px; font-weight: 800; color: #1e3a8a; border-bottom: 1.5px solid #e2e8f0;
      padding-bottom: 4px; margin: 0 0 9px 0; page-break-after: avoid;
    }}
    h3 {{ font-size: 12.5px; font-weight: 700; color: #334155; margin: 8px 0 4px 0; page-break-after: avoid; }}
    h4 {{ font-size: 12px; font-weight: 700; margin: 0 0 6px 0; }}
    .prose {{ margin: 0 0 8px 0; color: #1e293b; text-align: left; }}
    .kw {{ color: #3730a3; font-weight: 700; }}
    .concept-card, .sub-block {{
      background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3px solid #4f46e5;
      border-radius: 6px; padding: 9px 12px; margin-bottom: 8px; page-break-inside: avoid;
    }}
    .concept-title {{ font-weight: 700; color: #0f172a; margin-bottom: 3px; font-size: 12.5px; }}
    .bullet-list, .num-list {{ margin: 4px 0 8px 0; padding-left: 20px; }}
    .bullet-list li, .num-list li {{ margin-bottom: 5px; color: #1e293b; }}
    .formula-box {{
      background: #fefce8; border: 1px solid #fde047; border-left: 4px solid #ca8a04;
      border-radius: 6px; padding: 8px 12px; margin-bottom: 8px; page-break-inside: avoid;
    }}
    .formula-expr {{ font-family: "Consolas", monospace; font-weight: 700; color: #854d0e; font-size: 12.5px; margin-bottom: 2px; }}
    .formula-desc {{ font-size: 12px; color: #334155; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .pros-box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 6px; padding: 9px 12px; page-break-inside: avoid; }}
    .pros-box h4 {{ color: #166534; }}
    .cons-box {{ background: #fff1f2; border: 1px solid #fecdd3; border-radius: 6px; padding: 9px 12px; page-break-inside: avoid; }}
    .cons-box h4 {{ color: #9f1239; }}
    .summary-box {{ background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 6px; padding: 10px 12px; color: #1e293b; }}
    .remember-box {{ background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 6px; padding: 9px 12px; page-break-inside: avoid; }}
    .footer {{
      border-top: 1px solid #e2e8f0; margin-top: 18px; padding-top: 8px;
      font-size: 10px; color: #94a3b8; display: flex; justify-content: space-between;
    }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <span class="badge">Academic Study Notes</span>
      <div class="meta-sub">Generated on {html.escape(now_str)} • LaMini-Flan-T5</div>
    </div>
    <div>{cats_html}</div>
  </div>
  <div class="video-card">
    {thumb_html}
    <div>
      <h1 class="topic-title">{topic_name}</h1>
      <div class="video-url">https://www.youtube.com/watch?v={safe_vid}</div>
    </div>
  </div>
  {body_sections}
  <div class="footer">
    <span>YouTube Educational Study Notes • LaMini-Flan-T5</span>
    <span>Video ID: {safe_vid}</span>
  </div>
</body>
</html>"""


def generate_study_notes_pdf(
    video_id: str,
    title: Optional[str],
    detected_categories: List[str],
    notes: Dict[str, Any],
) -> bytes:
    """Render structured academic study notes to an A4 PDF binary."""
    thumb_uri = _fetch_thumbnail_data_uri(video_id)
    notes_html = _build_study_notes_html(
        video_id=video_id,
        title=title,
        detected_categories=detected_categories,
        notes=notes,
        thumb_data_uri=thumb_uri,
    )
    return _render_html_to_pdf(notes_html, "study_notes.html", "study_notes.pdf")


def safe_notes_filename(title: Optional[str], video_id: str, ext: str = "pdf") -> str:
    """Generate a clean ASCII-safe filename for study notes downloads."""
    raw = title or video_id or "study_notes"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")[:48]
    if not cleaned:
        cleaned = video_id or "study_notes"
    clean_ext = ext.lower().lstrip(".")
    return f"{cleaned}_study_notes.{clean_ext}"


def safe_pdf_filename(title: Optional[str], video_id: str, language: str = "en") -> str:
    """Generate a clean ASCII-safe filename for Content-Disposition download."""
    raw = title or video_id or "youtube_summary"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")[:48]
    if not cleaned:
        cleaned = video_id or "youtube_summary"
    lang = re.sub(r"[^a-zA-Z0-9]+", "", language or "en") or "en"
    return f"{cleaned}_{lang}_summary.pdf"
