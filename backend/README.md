# Abstractive Summarization of YouTube Videos using LaMini-Flan-T5 LLM

Backend service built with **FastAPI**, **PyTorch**, and Hugging Face's **LaMini-Flan-T5** for performing Map-Reduce abstractive summarization on YouTube video transcripts.

---

## Tech Stack

- **Framework**: Python 3.10+, [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/)
- **Model & Inference**: [Hugging Face Transformers](https://huggingface.co/docs/transformers/index), [PyTorch](https://pytorch.org/)
  - Default Model: [`MBZUAI/LaMini-Flan-T5-248M`](https://huggingface.co/MBZUAI/LaMini-Flan-T5-248M) (~990 MB)
  - Configurable to [`MBZUAI/LaMini-Flan-T5-783M`](https://huggingface.co/MBZUAI/LaMini-Flan-T5-783M) (~3.1 GB) via `.env`
- **Transcript Extraction**: [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api)
- **Validation & Settings**: [Pydantic v2](https://docs.pydantic.dev/) and `pydantic-settings`
- **CORS**: Configured for `http://localhost:5173` (Vite / React) and `http://localhost:3000` (Next.js / React)
- **Testing & Metrics**: [pytest](https://docs.pytest.org/), [rouge-score](https://pypi.org/project/rouge-score/)

---

## Summarization Pipeline (8 Steps)

1. **URL Extraction**: Extracts 11-character video IDs from all standard YouTube formats (`watch?v=`, `youtu.be/`, `/embed/`, `/shorts/`, `/v/`, `/live/` with arbitrary query parameters). Returns HTTP 400 on invalid URLs.
2. **Transcript Retrieval**: Fetches captions via `youtube-transcript-api`, prioritizing:
   1. Manual English captions (`en`, `en-US`, `en-GB`, etc.)
   2. Auto-generated English captions
   3. Auto-translates foreign-language tracks to English
   Handles edge cases with HTTP status codes: `VideoUnavailable` (404), `TranscriptsDisabled` (422), `NoTranscriptFound` (422), `TooManyRequests` / IP block (503).
3. **Cleaning & Punctuation**: Removes sound tags (e.g., `[Music]`, `[Applause]`, `[Laughter]`), normalizes whitespace, and restores basic punctuation/capitalization for unpunctuated auto-captions.
4. **Token-Aware Chunking**: Splits cleaned transcript into ~400-word chunks bounded by sentence boundaries with ~50-word overlap. Chunks are strictly verified against the tokenizer to never exceed T5's 512-token limit (reserving tokens for the prompt prefix).
5. **Map Step**: Summarizes each chunk independently using beam search (`num_beams=4`, `no_repeat_ngram_size=3`, prompt prefix `"Summarize the following text:\n"`).
6. **Reduce Step**: Concatenates intermediate chunk summaries. If the concatenated summary exceeds the input budget, it recursively chunks and reduces until it fits, then synthesizes the final coherent summary tailored to the requested length (`short`, `medium`, `detailed`).
7. **Bullet Point Extraction**: Splits the final summary into sentences, ranking informativeness (length, content word density, and position) to return the 4–6 most substantive key takeaways.
8. **Statistics & Caching**: Computes transcript word count, summary word count, compression ratio, chunk count, and execution time, caching results in a thread-safe in-memory LRU cache keyed by `(video_id, length)`.

---

## Project Structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app, CORS, lifespan, global exception handler, routes
│   ├── config.py               # Pydantic Settings configuration from .env
│   ├── schemas.py              # Pydantic request and response schemas
│   └── services/
│       ├── __init__.py
│       ├── youtube.py          # Video ID parsing & transcript fetching with fallbacks
│       ├── preprocess.py       # Cleaning, punctuation restoration, chunking, bullet extraction
│       └── summarizer.py       # LaMini-Flan-T5 inference, Map-Reduce pipeline, LRU cache
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # Test fixtures and ML model mocks
│   ├── test_youtube.py         # URL extraction & transcript error handling tests
│   ├── test_preprocess.py      # Text cleaning, chunking, and bullet point tests
│   └── test_api.py             # Endpoint tests (/api/health and /api/summarize)
├── scripts/
│   ├── __init__.py
│   └── evaluate_rouge.py       # ROUGE-1, ROUGE-2, and ROUGE-L benchmark evaluation script
├── requirements.txt            # Python dependencies
├── .env.example                # Example environment variables
├── .gitignore
└── README.md
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.10 or higher
- Optional: NVIDIA GPU with CUDA drivers installed for accelerated inference

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on PyTorch & CUDA:**
> By default, `pip install -r requirements.txt` installs the default PyTorch wheels. For dedicated CUDA acceleration, refer to [PyTorch Get Started](https://pytorch.org/get-started/locally/) to install the appropriate CUDA wheel:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu118
> ```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Default settings in `.env`:
```ini
MODEL_NAME=MBZUAI/LaMini-Flan-T5-248M
DEVICE=
DEBUG=False
CORS_ORIGINS=http://localhost:5173,http://localhost:3000
MAX_INPUT_TOKENS=512
CHUNK_WORD_TARGET=400
CHUNK_OVERLAP_WORDS=50
NUM_BEAMS=4
NO_REPEAT_NGRAM_SIZE=3
CACHE_MAX_SIZE=128
```

> **First-Run Model Download Size Notice:**
> - When running the application for the first time, Hugging Face will automatically download the model weights to your local cache (`~/.cache/huggingface/hub/`).
> - `MBZUAI/LaMini-Flan-T5-248M`: **~990 MB**
> - `MBZUAI/LaMini-Flan-T5-783M`: **~3.1 GB**
> Ensure you have an active internet connection on the initial run. Subsequent startups will load directly from local cache.

---

## Running the Server

Start the FastAPI application with Uvicorn:

```bash
uvicorn app.main:app --reload
```

The server will be available at:
- **API URL**: `http://localhost:8000`
- **Interactive Swagger Docs**: `http://localhost:8000/docs`
- **ReDoc Documentation**: `http://localhost:8000/redoc`

---

## API Endpoints & Example Usage

### 1. Health Check
`GET /api/health`

**Example Request:**
```bash
curl -X GET "http://localhost:8000/api/health"
```

**Response (200 OK):**
```json
{
  "status": "ok",
  "model": "MBZUAI/LaMini-Flan-T5-248M",
  "device": "cpu"
}
```

---

### 2. Summarize Video
`POST /api/summarize`

**Parameters:**
- `url` (string, required): YouTube video URL (any format).
- `length` (string, optional): `"short"`, `"medium"` (default), or `"detailed"`.
- `language` (string, optional): Target transcript language code (default: `"en"`).

**Example Request:**
```bash
curl -X POST "http://localhost:8000/api/summarize" \
     -H "Content-Type: application/json" \
     -d '{
       "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
       "length": "medium",
       "language": "en"
     }'
```

**Response (200 OK):**
```json
{
  "video_id": "dQw4w9WgXcQ",
  "title": "Rick Astley - Never Gonna Give You Up (Official Music Video)",
  "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
  "summary": "This video features Rick Astley expressing heartfelt commitment and devotion to his partner. He emphasizes honesty, reliability, and emotional transparency throughout the song. The lyrics reiterate that he will never abandon, disappoint, or hurt the person he loves. It concludes by highlighting the importance of mutual understanding in a lasting romantic relationship.",
  "bullet_points": [
    "Rick Astley emphasizes enduring devotion, loyalty, and emotional reliability.",
    "The song assures that he will never abandon, let down, or mislead his partner.",
    "The lyrics focus on open communication, mutual trust, and transparent intentions.",
    "The performance highlights commitment as the foundation of strong relationships."
  ],
  "stats": {
    "transcript_words": 348,
    "summary_words": 62,
    "compression_ratio": 0.1782,
    "chunks": 1,
    "processing_time_sec": 3.42
  }
}
```

---

## Running Automated Tests

Run the test suite with `pytest`:

```bash
pytest
```

To run with verbose output and test names:
```bash
pytest -v
```

All tests mock external HTTP calls (YouTube transcripts and metadata) as well as the PyTorch model weights, allowing tests to execute in seconds without downloading model files or requiring internet access.

---

## Optional: ROUGE Evaluation Script

To evaluate abstractive summarization quality against gold reference summaries:

```bash
python scripts/evaluate_rouge.py
```

To run against a custom benchmark JSON file:
```bash
python scripts/evaluate_rouge.py --dataset path/to/benchmark.json --model MBZUAI/LaMini-Flan-T5-248M
```

Benchmark output displays ROUGE-1, ROUGE-2, and ROUGE-L Precision, Recall, and F1 metrics for each item and averages them across the dataset.
