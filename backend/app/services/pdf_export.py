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
from typing import List, Optional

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
    browser = _find_browser_executable()
    if not browser:
        raise RuntimeError("No headless Chrome or Edge browser found on this system for PDF export.")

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

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = os.path.join(tmpdir, "summary_report.html")
        pdf_path = os.path.join(tmpdir, "summary_report.pdf")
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
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if result.returncode != 0 or not os.path.exists(pdf_path):
            logger.error("Headless PDF export failed (code=%s): %s", result.returncode, result.stderr)
            raise RuntimeError("Failed to generate PDF document.")

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        if len(pdf_bytes) < 100 or not pdf_bytes.startswith(b"%PDF"):
            raise RuntimeError("Generated PDF output was invalid or empty.")
        return pdf_bytes


def safe_pdf_filename(title: Optional[str], video_id: str, language: str = "en") -> str:
    """Generate a clean ASCII-safe filename for Content-Disposition download."""
    raw = title or video_id or "youtube_summary"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")[:48]
    if not cleaned:
        cleaned = video_id or "youtube_summary"
    lang = re.sub(r"[^a-zA-Z0-9]+", "", language or "en") or "en"
    return f"{cleaned}_{lang}_summary.pdf"
