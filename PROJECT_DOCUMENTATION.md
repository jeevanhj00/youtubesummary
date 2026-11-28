# Project Documentation & Presentation Guide
## Abstractive Summarization of YouTube Videos using LaMini-Flan-T5 LLM

Please refer to the comprehensive project documentation compiled for your project:
- System Architecture Diagram (Mermaid)
- Complete Tech Stack Breakdown (Frontend, Backend, ML Engine, Caching)
- The 8-Step Engineering Pipeline
- LaMini-Flan-T5 Model Deep Dive
- Complete 12-Slide PowerPoint Presentation (PPT) Content with Speaking Notes
- Top 10 Viva & Interview Questions with Answers

---

### Key Summary Table for Quick Reference:

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | HTML5, Tailwind CSS, Vanilla JS | Dark-mode glassmorphic single-page app, YouTube embed player, stats dashboard |
| **Backend** | Python 3.10+, FastAPI, Uvicorn | High-throughput asynchronous REST API with Swagger documentation |
| **LLM Model** | `MBZUAI/LaMini-Flan-T5-248M` | 248M parameter seq2seq transformer fine-tuned on instruction datasets |
| **Summarization** | Map-Reduce with Beam Search | Overcomes 512-token limit using sentence chunking and recursive reduction |
| **Cache** | In-Memory LRU Cache | Instant sub-millisecond retrieval for previously processed videos |
| **Captions** | `youtube-transcript-api` | Extraction of manual and auto-generated transcripts with translation fallback |
| **Evaluation** | ROUGE-1, ROUGE-2, ROUGE-L | Quantifiable NLP benchmark metrics |

For the full detailed documentation, view the artifact generated in the conversation or open `project_documentation.md`.
