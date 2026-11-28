# YouTube AI Summarizer (`LaMini-Flan-T5`)

Fast (<10s) abstractive YouTube video summarization with automatic language detection, captionless fallback (video description + Whisper ASR), 10-language translation, and server-side A4 PDF report export.

## Features
- **Under 10-Second Summaries:** Uses `MBZUAI/LaMini-Flan-T5-77M` with physical-core CPU threading, timeline-stratified extractive distillation, and strict YouTube fetch timeouts.
- **Automatic Video Language Detection:** Detects the video's spoken/title language on URL paste (`English`, `Kannada`, `Hindi`, `Tamil`, `Telugu`, `Malayalam`, `Japanese`, `Russian`, `French`, `German`).
- **English Summary by Default + Multi-Language Switcher:** Always generates clean English summaries by default, with 1-click translation into 10 languages in the results toolbar.
- **Captionless Video Fallback:** Automatically extracts cleaned video descriptions or streams audio through `yt-dlp` + `faster-whisper` when subtitles are disabled.
- **One-Click PDF Export:** Generates a formatted, selectable-text A4 PDF containing the video thumbnail, stats, Executive Summary, and Key Takeaways.

## Local Quick Start (Windows)
Double-click [`launch.bat`](launch.bat), or run manually:
```powershell
cd backend
.\venv\Scripts\activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000**.

## Deployment

### 1. Full-Stack Cloud Deployment (Recommended — Hugging Face Spaces / Docker)
Because the backend runs Python + PyTorch (`LaMini-Flan-T5-77M`), GitHub Pages alone can only host the static frontend. The included [`Dockerfile`](Dockerfile) deploys **both** the FastAPI ML backend and the web UI:
1. Create a new Space on **Hugging Face Spaces** (SDK: **Docker**, free 16GB RAM tier).
2. Connect or push this GitHub repository (`jeevanhj00/youtubesummary`).
3. Hugging Face builds the `Dockerfile` and serves the live app on port `7860`.

### 2. GitHub Pages (Frontend) + GitHub Actions CI
- `.github/workflows/ci.yml` automatically runs `pytest -v` on every push.
- `.github/workflows/pages.yml` deploys `frontend/` to GitHub Pages (`Settings → Pages → Source: GitHub Actions`). When opened on `github.io`, click the backend status pill in the top-right header to point to your live backend URL (e.g., your Hugging Face Space or `http://localhost:8000`).
