"""Educational Content Detector and Structured Study Notes Generator using LaMini-Flan-T5."""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.services.preprocess import (
    STOPWORDS,
    chunk_text,
    distill_long_transcript,
    split_sentences,
)
from app.services.summarizer import summarizer_service

logger = logging.getLogger(__name__)

# Category keyword taxonomy for Educational Content Detection
EDUCATIONAL_TAXONOMY: Dict[str, List[str]] = {
    "Computer Science": [
        "algorithm", "algorithms", "data structure", "data structures", "complexity",
        "big o", "recursion", "binary tree", "graph", "traversal", "compiler",
        "operating system", "virtual memory", "paging", "tlb", "database", "sql",
        "b-tree", "indexing", "network", "distributed system", "machine learning",
        "neural network", "deep learning", "transformer", "self-attention",
        "backpropagation", "artificial intelligence", "cryptography", "concurrency",
        "thread", "process", "cache", "cpu", "automata", "turing", "nlp",
    ],
    "Programming": [
        "programming", "python", "javascript", "typescript", "java", "c++", "rust",
        "golang", "function", "functions", "variable", "variables", "class", "object",
        "inheritance", "polymorphism", "loop", "array", "dictionary", "hash map",
        "api", "rest", "framework", "react", "fastapi", "django", "debugging",
        "syntax", "compiler", "interpreter", "git", "coding", "code", "developer",
        "software engineering", "unit test", "async", "await", "numpy", "pandas",
    ],
    "Engineering": [
        "engineering", "circuit", "circuits", "voltage", "current", "resistor",
        "capacitor", "transistor", "semiconductor", "microcontroller", "signal processing",
        "control system", "thermodynamics", "heat engine", "mechanics", "statics",
        "dynamics", "fluid mechanics", "cad", "robotics", "system design",
        "architecture", "scalability", "latency", "throughput", "embedded",
    ],
    "Mathematics": [
        "mathematics", "math", "calculus", "derivative", "integral", "differential",
        "matrix", "matrices", "vector", "vectors", "linear algebra", "eigenvalue",
        "eigenvector", "determinant", "probability", "statistics", "distribution",
        "variance", "theorem", "proof", "equation", "equations", "polynomial",
        "logarithm", "trigonometry", "geometry", "topology", "optimization",
        "gradient", "regression", "bayes", "fourier",
    ],
    "Science": [
        "science", "physics", "chemistry", "biology", "quantum", "atom", "atoms",
        "molecule", "molecules", "chemical", "reaction", "cell", "cells", "dna",
        "rna", "genetics", "evolution", "gravity", "relativity", "entropy",
        "energy", "momentum", "force", "neuroscience", "astronomy", "photosynthesis",
        "electromagnetism", "wave", "optics", "experiment", "hypothesis",
    ],
    "Technology": [
        "technology", "cloud computing", "docker", "kubernetes", "container",
        "virtual machine", "hypervisor", "cybersecurity", "encryption", "blockchain",
        "gpu", "tpu", "hardware", "processor", "microservices", "llm",
        "large language model", "generative ai", "devops", "iot", "5g",
    ],
    "Academic Lectures": [
        "lecture", "professor", "university", "college", "course", "syllabus",
        "curriculum", "module", "chapter", "semester", "exam", "midterm", "final exam",
        "homework", "assignment", "textbook", "mit", "stanford", "nptel", "harvard",
        "cs50", "academy", "academic", "classroom",
    ],
    "Tutorials & Explanations": [
        "tutorial", "crash course", "explained", "introduction to", "fundamentals",
        "basics", "step by step", "step-by-step", "walkthrough", "deep dive",
        "how does", "how to", "beginners guide", "beginner's guide", "learn",
        "lesson", "study", "concept", "concepts", "definition", "for example",
    ],
}

# Signals strongly associated with non-educational entertainment videos
NON_EDUCATIONAL_SIGNALS: List[str] = [
    "official music video", "official video", "official audio", "lyric video",
    "lyrics", "music video", "remix", "feat.", "ft.", "concert", "live performance",
    "never gonna give you up", "full song", "album", "soundtrack", "karaoke",
    "prank", "vlog", "daily vlog", "mukbang", "unboxing", "reaction video",
    "gameplay", "let's play", "walkthrough gameplay", "highlight reel",
    "comedy skit", "stand-up comedy", "trailer", "teaser", "movie clip",
    "dance cover", "tiktok compilation", "meme compilation",
]

# Academic discourse indicators inside spoken transcripts
INSTRUCTIONAL_PHRASES: List[str] = [
    "defined as", "is defined", "refers to", "means that", "is a type of",
    "for example", "for instance", "let's understand", "in this lecture",
    "in this tutorial", "today we will learn", "let's look at", "let's see how",
    "important concept", "key takeaway", "formula", "equation", "theorem",
    "advantage", "disadvantage", "limitation", "trade-off", "therefore",
    "step one", "step two", "firstly", "secondly", "in summary", "in conclusion",
    "time complexity", "space complexity", "diagram", "architecture",
]


def detect_educational_content(
    title: Optional[str],
    transcript_text: str,
) -> Dict[str, Any]:
    """Classify whether a YouTube video is educational and identify its academic domains.

    Uses multi-signal lexical & discourse scoring across title and transcript text
    covering Computer Science, Programming, Engineering, Mathematics, Science,
    Technology, Academic Lectures, and Tutorials.
    """
    title_str = (title or "").strip()
    combined_lower = f"{title_str}\n{transcript_text}".lower()
    title_lower = title_str.lower()

    # Count non-educational indicators (strong weight when present in title)
    non_ed_hits = 0
    for marker in NON_EDUCATIONAL_SIGNALS:
        if marker in title_lower:
            non_ed_hits += 3
        elif marker in combined_lower:
            non_ed_hits += 1

    # Score each educational category
    category_scores: Dict[str, int] = {}
    matched_terms: List[str] = []

    for category, keywords in EDUCATIONAL_TAXONOMY.items():
        score = 0
        for kw in keywords:
            pattern = r"\b" + re.escape(kw) + r"\b"
            title_matches = len(re.findall(pattern, title_lower))
            body_matches = len(re.findall(pattern, combined_lower))
            if title_matches > 0:
                score += title_matches * 4
                matched_terms.append(kw)
            elif body_matches > 0:
                score += min(body_matches, 4)
                matched_terms.append(kw)
        if score > 0:
            category_scores[category] = score

    # Instructional discourse markers in transcript
    discourse_hits = sum(1 for phrase in INSTRUCTIONAL_PHRASES if phrase in combined_lower)

    total_ed_score = sum(category_scores.values()) + discourse_hits * 2
    sorted_cats = [
        cat for cat, sc in sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
        if sc >= 2
    ]

    # Decision rule: require meaningful educational signal & outweigh non-educational noise
    is_educational = (total_ed_score >= 6 and (total_ed_score > non_ed_hits * 2.5)) or (
        len(sorted_cats) >= 2 and total_ed_score >= 5 and non_ed_hits <= 2
    )

    # Confidence normalized to [0.05, 0.99]
    raw_conf = (total_ed_score - non_ed_hits * 2.0) / max(10.0, total_ed_score + non_ed_hits * 2.0 + 4.0)
    confidence = round(float(min(0.99, max(0.05, 0.5 + raw_conf * 0.5 if is_educational else 0.35 - abs(raw_conf) * 0.25))), 2)

    if is_educational:
        if not sorted_cats:
            sorted_cats = ["Tutorials & Explanations"]
        message = (
            f"Educational content detected ({', '.join(sorted_cats[:3])}). "
            "Generating structured academic study notes."
        )
    else:
        message = (
            "This video does not appear to be educational or academic content. "
            "Detailed academic study notes are intended for educational videos covering "
            "Computer Science, Programming, Engineering, Mathematics, Science, Technology, "
            "Academic Lectures, or Tutorials. You can still use 'Generate Summary' for a concise overview."
        )

    return {
        "is_educational": bool(is_educational),
        "confidence": confidence,
        "detected_categories": sorted_cats[:4] if is_educational else [],
        "matched_signals": sorted(set(matched_terms))[:12],
        "message": message,
    }


def _safe_t5_generate(prompt: str, min_length: int = 20, max_new_tokens: int = 120) -> str:
    """Invoke LaMini-Flan-T5 safely while remaining compatible with test mocks."""
    if not summarizer_service.is_loaded:
        summarizer_service.load_model()

    # Use generate_text on SummarizerService; fall back to summarize_transcript if a test mock lacks real tensors
    try:
        out = summarizer_service.generate_text(
            prompt=prompt,
            min_length=min_length,
            max_new_tokens=max_new_tokens,
            max_input_tokens=460,
        )
        if out and isinstance(out, str):
            return out.strip()
    except Exception as exc:
        logger.debug("generate_text fallback triggered (%s), trying summarize_transcript", exc)

    from app.schemas import SummaryLength
    fallback_text = prompt.split(":\n", 1)[-1] if ":\n" in prompt else prompt
    summary, _ = summarizer_service.summarize_transcript(fallback_text, SummaryLength.MEDIUM)
    return summary.strip()


def _extract_technical_keywords(text: str, title: Optional[str] = None, max_terms: int = 12) -> List[str]:
    """Extract genuine domain technical terms, acronyms, and multi-word noun phrases from transcript."""
    term_scores: Dict[str, float] = {}

    # 1. Acronyms & PascalCase/CamelCase/hyphenated technical terms (e.g., TLB, BFS, B+Tree, O(V + E), API)
    acronyms = re.findall(r"\b[A-Z][A-Za-z0-9+_-]{1,18}\b", text)
    for acr in acronyms:
        low = acr.lower()
        if low in STOPWORDS or low in {"today", "however", "therefore", "finally", "first", "second", "hello", "welcome", "please"}:
            continue
        if len(acr) >= 2 and (acr.isupper() or any(ch.isdigit() or ch in "+-_" for ch in acr)):
            term_scores[acr] = term_scores.get(acr, 0.0) + 2.5

    # 2. Known taxonomy terms appearing in transcript/title
    combined_lower = f"{title or ''} {text}".lower()
    for keywords in EDUCATIONAL_TAXONOMY.values():
        for kw in keywords:
            if len(kw) < 3:
                continue
            hits = len(re.findall(r"\b" + re.escape(kw) + r"\b", combined_lower))
            if hits > 0:
                display = kw.upper() if kw in {"sql", "api", "cpu", "gpu", "tpu", "tlb", "nlp", "dna", "rna", "iot", "llm"} else kw.title()
                term_scores[display] = term_scores.get(display, 0.0) + hits * (2.0 if " " in kw else 1.3)

    # 3. High-frequency non-stopword content terms
    words = re.findall(r"\b[a-zA-Z]{5,}\b", text.lower())
    freq: Dict[str, int] = {}
    for w in words:
        if w not in STOPWORDS:
            freq[w] = freq.get(w, 0) + 1
    for w, count in freq.items():
        if count >= 2 and w not in {"example", "following", "another", "because", "between", "through", "actually", "basically"}:
            cap = w.title()
            if cap not in term_scores:
                term_scores[cap] = count * 0.8

    ranked = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)
    # Deduplicate case-insensitively
    selected: List[str] = []
    seen_lower = set()
    for term, _ in ranked:
        low = term.lower()
        if low not in seen_lower:
            seen_lower.add(low)
            selected.append(term)
        if len(selected) >= max_terms:
            break
    return selected


def _highlight_keywords_in_text(text: str, keywords: List[str]) -> str:
    """Bold-highlight key technical terms on first/prominent occurrences using **term**."""
    if not text or not keywords:
        return text
    result = text
    # Sort longest first so multi-word terms take priority over single-word substrings
    for kw in sorted(keywords, key=len, reverse=True):
        if len(kw) < 3:
            continue
        pattern = re.compile(r"(?<!\*)\b(" + re.escape(kw) + r")\b(?!\*)", re.IGNORECASE)
        # Highlight up to 2 occurrences per paragraph to keep text clean & readable
        result = pattern.sub(r"**\1**", result, count=2)
    return result


def _extract_definitions(sentences: List[str]) -> List[Dict[str, str]]:
    """Extract explicit definitions grounded strictly in transcript sentences."""
    patterns = [
        re.compile(r"^([A-Z][A-Za-z0-9\s\-+/]{2,45}?)\s+(?:is defined as|refers to|means|is a type of|is an abstraction that|is a collection of|is a disk-backed|is a hardware|sets the|represents)\s+(.+)$", re.IGNORECASE),
        re.compile(r"^([A-Z][A-Za-z0-9\s\-+/]{2,45}?)\s+(?:is|are)\s+(?:a|an|the)\s+([^,.]{12,180}[.]?)$", re.IGNORECASE),
    ]
    definitions: List[Dict[str, str]] = []
    seen_terms = set()
    for sent in sentences:
        s = sent.strip()
        if len(s.split()) < 6 or len(s.split()) > 45:
            continue
        for pat in patterns:
            m = pat.match(s)
            if m:
                raw_term = m.group(1).strip(" ,.;:-")
                # Clean leading determiners from term
                raw_term = re.sub(r"^(?:a|an|the)\s+", "", raw_term, flags=re.IGNORECASE).strip()
                if 1 <= len(raw_term.split()) <= 5 and raw_term.lower() not in seen_terms:
                    if raw_term.lower() in {"this", "that", "it", "they", "here", "there", "what"}:
                        continue
                    seen_terms.add(raw_term.lower())
                    definitions.append({
                        "term": raw_term[:1].upper() + raw_term[1:],
                        "definition": s,
                    })
                break
        if len(definitions) >= 8:
            break
    return definitions


def _extract_examples(sentences: List[str]) -> List[str]:
    """Extract concrete examples explicitly mentioned in the transcript."""
    example_re = re.compile(
        r"\b(for example|for instance|such as|consider|suppose|let's say|imagine|as an illustration)\b",
        re.IGNORECASE,
    )
    examples: List[str] = []
    for sent in sentences:
        if example_re.search(sent) and len(sent.split()) >= 7:
            cleaned = sent.strip()
            if cleaned not in examples:
                examples.append(cleaned)
        if len(examples) >= 6:
            break
    return examples


def _extract_formulas(sentences: List[str]) -> List[Dict[str, str]]:
    """Extract mathematical, physical, or algorithmic complexity formulas present in transcript."""
    eq_pattern = re.compile(
        r"([A-Za-z0-9_Δδεηλθσ]+\s*(?:\([^)]+\))?\s*=\s*[A-Za-z0-9_Δδεηλθσ\s+\-*/^()]+)"
    )
    big_o_pattern = re.compile(r"\bO\([A-Za-z0-9\s+\-*^log]+\)")
    formula_cue_re = re.compile(
        r"\b(formula|equation|expressed as|efficiency|complexity|determinant|characteristic equation|time complexity|space complexity)\b",
        re.IGNORECASE,
    )

    formulas: List[Dict[str, str]] = []
    seen_expr = set()
    for sent in sentences:
        has_eq = eq_pattern.search(sent)
        has_bigo = big_o_pattern.search(sent)
        has_cue = formula_cue_re.search(sent)

        if has_eq or has_bigo or (has_cue and any(sym in sent for sym in ("=", "O(", "/", "^", "*"))):
            expr = ""
            if has_eq:
                expr = has_eq.group(1).strip(" .,;:")
            elif has_bigo:
                expr = has_bigo.group(0).strip()
            if expr and expr.lower() not in seen_expr and len(expr) >= 3:
                seen_expr.add(expr.lower())
                formulas.append({
                    "formula": expr,
                    "explanation": sent.strip(),
                })
        if len(formulas) >= 6:
            break
    return formulas


def _extract_advantages_disadvantages(sentences: List[str]) -> Dict[str, List[str]]:
    """Extract explicitly stated advantages and disadvantages/limitations from transcript."""
    adv_re = re.compile(
        r"\b(advantage|advantages|benefit|benefits|pros|strength|faster|eliminates|improves|enables|efficient|speeds up)\b",
        re.IGNORECASE,
    )
    disadv_re = re.compile(
        r"\b(disadvantage|disadvantages|drawback|drawbacks|limitation|limitations|cons|fails when|slower|overhead|fragmentation|trade-off|risk|challenge)\b",
        re.IGNORECASE,
    )

    advantages: List[str] = []
    disadvantages: List[str] = []

    for sent in sentences:
        s = sent.strip()
        if len(s.split()) < 6:
            continue
        is_dis = bool(disadv_re.search(s))
        is_adv = bool(adv_re.search(s))
        if is_dis and not s.lower().startswith("advantage"):
            if s not in disadvantages:
                disadvantages.append(s)
        elif is_adv:
            if s not in advantages:
                advantages.append(s)

    return {
        "advantages": advantages[:5],
        "disadvantages": disadvantages[:5],
    }


def _extract_technical_term_glossary(
    keywords: List[str],
    sentences: List[str],
    definitions: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    """Build glossary entries for key technical terms grounded in transcript sentences."""
    def_map = {d["term"].lower(): d["definition"] for d in definitions}
    glossary: List[Dict[str, str]] = []

    for kw in keywords[:10]:
        low = kw.lower()
        if low in def_map:
            glossary.append({"term": kw, "context": def_map[low]})
            continue
        # Find the clearest sentence mentioning this technical term
        matching = [
            s.strip() for s in sentences
            if re.search(r"\b" + re.escape(kw) + r"\b", s, re.IGNORECASE) and 7 <= len(s.split()) <= 45
        ]
        if matching:
            glossary.append({"term": kw, "context": matching[0]})

    return glossary[:8]


def _segment_transcript_sections(cleaned_transcript: str, max_sections: int = 6) -> List[str]:
    """Divide short or long transcripts into balanced chronological sections preserving all parts."""
    chunks = chunk_text(
        text=cleaned_transcript,
        tokenizer=summarizer_service.tokenizer,
        max_input_tokens=430,
        target_words=280,
        overlap_words=25,
        prompt_prefix="Explain the key concepts in simple English:\n",
    )
    if not chunks:
        return []
    if len(chunks) <= max_sections:
        return chunks

    # Group contiguous chunks into max_sections macro-sections and distill each preserving timeline coverage
    group_size = (len(chunks) + max_sections - 1) // max_sections
    sections: List[str] = []
    for start in range(0, len(chunks), group_size):
        group_text = " ".join(chunks[start : start + group_size])
        distilled = distill_long_transcript(
            text=group_text,
            tokenizer=summarizer_service.tokenizer,
            max_input_tokens=420,
            prompt_prefix="Explain the key concepts in simple English:\n",
        )
        if distilled:
            sections.append(distilled)
    return sections


def _build_markdown_notes(notes_data: Dict[str, Any]) -> str:
    """Render structured notes dictionary into clean Markdown containing only populated sections."""
    lines: List[str] = []
    lines.append(f"# {notes_data['topic_name']}\n")

    if notes_data.get("introduction"):
        lines.append("## 1. Introduction")
        lines.append(notes_data["introduction"] + "\n")

    if notes_data.get("important_concepts"):
        lines.append("## 2. Important Concepts")
        for idx, item in enumerate(notes_data["important_concepts"], start=1):
            lines.append(f"### {idx}. {item['heading']}")
            lines.append(item["explanation"] + "\n")

    if notes_data.get("definitions"):
        lines.append("## 3. Definitions")
        for item in notes_data["definitions"]:
            lines.append(f"- **{item['term']}**: {item['definition']}")
        lines.append("")

    if notes_data.get("key_points"):
        lines.append("## 4. Key Points")
        for idx, pt in enumerate(notes_data["key_points"], start=1):
            lines.append(f"{idx}. {pt}")
        lines.append("")

    if notes_data.get("detailed_explanations"):
        lines.append("## 5. Detailed Explanations")
        for sec in notes_data["detailed_explanations"]:
            lines.append(f"### {sec['section_title']}")
            lines.append(sec["content"] + "\n")

    if notes_data.get("examples"):
        lines.append("## 6. Examples")
        for idx, ex in enumerate(notes_data["examples"], start=1):
            lines.append(f"{idx}. {ex}")
        lines.append("")

    if notes_data.get("important_formulas"):
        lines.append("## 7. Important Formulas")
        for f in notes_data["important_formulas"]:
            lines.append(f"- `{f['formula']}` — {f['explanation']}")
        lines.append("")

    adv_dis = notes_data.get("advantages_and_disadvantages")
    if adv_dis and (adv_dis.get("advantages") or adv_dis.get("disadvantages")):
        lines.append("## 8. Advantages and Disadvantages")
        if adv_dis.get("advantages"):
            lines.append("### Advantages")
            for a in adv_dis["advantages"]:
                lines.append(f"- {a}")
        if adv_dis.get("disadvantages"):
            lines.append("### Disadvantages / Limitations")
            for d in adv_dis["disadvantages"]:
                lines.append(f"- {d}")
        lines.append("")

    if notes_data.get("important_technical_terms"):
        lines.append("## 9. Important Technical Terms")
        for t in notes_data["important_technical_terms"]:
            lines.append(f"- **{t['term']}**: {t['context']}")
        lines.append("")

    if notes_data.get("summary"):
        lines.append("## 10. Summary")
        lines.append(notes_data["summary"] + "\n")

    if notes_data.get("important_points_to_remember"):
        lines.append("## 11. Important Points to Remember")
        for pt in notes_data["important_points_to_remember"]:
            lines.append(f"- {pt}")
        lines.append("")

    return "\n".join(lines).strip()


def generate_study_notes(
    video_id: str,
    title: Optional[str],
    cleaned_transcript: str,
    force_generate: bool = False,
) -> Dict[str, Any]:
    """Generate structured academic study notes from an educational YouTube video transcript.

    Steps:
    1. Detect whether video content is educational.
    2. If non-educational (and not forced), return structured notice without fabricating notes.
    3. Segment transcript chronologically while preserving technical terms and long-video coverage.
    4. Use LaMini-Flan-T5 to synthesize section explanations, topic intro, and overall summary.
    5. Extract only transcript-supported Definitions, Examples, Formulas, Pros/Cons, and Technical Terms.
    """
    detection = detect_educational_content(title, cleaned_transcript)
    if not detection["is_educational"] and not force_generate:
        return {
            "video_id": video_id,
            "title": title,
            "is_educational": False,
            "confidence": detection["confidence"],
            "detected_categories": [],
            "message": detection["message"],
            "notes": None,
            "markdown": "",
        }

    sentences = split_sentences(cleaned_transcript)
    if not sentences:
        sentences = [cleaned_transcript]

    sections = _segment_transcript_sections(cleaned_transcript, max_sections=6)
    keywords = _extract_technical_keywords(cleaned_transcript, title=title, max_terms=12)

    # 1. Topic Name
    topic_name = (title or "").strip()
    if not topic_name:
        topic_prompt = f"Give a short clear academic topic title for this lecture:\n{sections[0] if sections else cleaned_transcript[:400]}"
        topic_name = _safe_t5_generate(topic_prompt, min_length=4, max_new_tokens=20).rstrip(".")

    # 2. Introduction (synthesized by LaMini-Flan-T5 from opening & distilled overview)
    intro_context = sections[0] if sections else cleaned_transcript[:800]
    intro_prompt = (
        f"Write a clear, student-friendly introduction explaining what this lecture on '{topic_name}' covers:\n"
        f"{intro_context}"
    )
    introduction_raw = _safe_t5_generate(intro_prompt, min_length=25, max_new_tokens=95)
    introduction = _highlight_keywords_in_text(introduction_raw, keywords)

    # 3. Section-by-section LaMini-Flan-T5 Detailed Explanations & Important Concepts
    detailed_explanations: List[Dict[str, str]] = []
    important_concepts: List[Dict[str, str]] = []

    for idx, sec_text in enumerate(sections, start=1):
        exp_prompt = (
            "Explain the important concepts from this educational transcript section in simple, clear English for students:\n"
            f"{sec_text}"
        )
        sec_explanation = _safe_t5_generate(exp_prompt, min_length=30, max_new_tokens=120)
        sec_keywords = _extract_technical_keywords(sec_text, max_terms=4)
        concept_heading = (
            " & ".join(sec_keywords[:2])
            if sec_keywords
            else f"Core Topic Part {idx}"
        )
        highlighted_exp = _highlight_keywords_in_text(sec_explanation, keywords)

        important_concepts.append({
            "heading": concept_heading,
            "explanation": highlighted_exp,
        })
        detailed_explanations.append({
            "section_title": f"Section {idx}: {concept_heading}",
            "content": highlighted_exp,
        })

    # 4. Definitions (only if supported by transcript)
    definitions = _extract_definitions(sentences)

    # 5. Key Points (synthesized chronologically from section explanations + salient transcript lines)
    key_points: List[str] = []
    for exp in detailed_explanations:
        first_sentences = split_sentences(exp["content"])
        if first_sentences:
            pt = first_sentences[0].strip()
            if pt not in key_points:
                key_points.append(pt)
    # Add up to 6 key points if sections were few
    if len(key_points) < 4:
        for sent in sentences:
            clean_s = sent.strip()
            if 8 <= len(clean_s.split()) <= 34 and clean_s not in key_points:
                if not re.match(r"^(hello|hi|welcome|thanks|thank you|good morning|before we)", clean_s.lower()):
                    key_points.append(_highlight_keywords_in_text(clean_s, keywords))
            if len(key_points) >= 6:
                break

    # 6. Examples (only if supported by transcript)
    examples = [_highlight_keywords_in_text(ex, keywords) for ex in _extract_examples(sentences)]

    # 7. Important Formulas (only if supported by transcript)
    important_formulas = _extract_formulas(sentences)

    # 8. Advantages and Disadvantages (only if supported by transcript)
    adv_dis = _extract_advantages_disadvantages(sentences)
    has_adv_dis = bool(adv_dis["advantages"] or adv_dis["disadvantages"])

    # 9. Important Technical Terms
    important_technical_terms = _extract_technical_term_glossary(keywords, sentences, definitions)

    # 10. Overall Summary (synthesized by LaMini-Flan-T5 from distilled full transcript)
    distilled_full = distill_long_transcript(
        cleaned_transcript,
        tokenizer=summarizer_service.tokenizer,
        max_input_tokens=400,
        prompt_prefix="Summarize the key educational takeaways of this lecture:\n",
    )
    summary_prompt = f"Summarize the key educational takeaways of this lecture:\n{distilled_full}"
    overall_summary_raw = _safe_t5_generate(summary_prompt, min_length=35, max_new_tokens=120)
    overall_summary = _highlight_keywords_in_text(overall_summary_raw, keywords)

    # 11. Important Points to Remember (exam revision checklist grounded in definitions/formulas/takeaways)
    remember_points: List[str] = []
    for f in important_formulas[:2]:
        remember_points.append(f"Formula / Complexity — {f['formula']}: {f['explanation']}")
    for d in definitions[:2]:
        remember_points.append(f"Remember Definition — **{d['term']}**: {d['definition']}")
    for pt in key_points:
        if len(remember_points) >= 6:
            break
        if pt not in remember_points:
            remember_points.append(pt)

    # Track only sections actually supported and populated
    included_sections = ["Topic Name", "Introduction", "Important Concepts"]
    if definitions:
        included_sections.append("Definitions")
    if key_points:
        included_sections.append("Key Points")
    if detailed_explanations:
        included_sections.append("Detailed Explanations")
    if examples:
        included_sections.append("Examples")
    if important_formulas:
        included_sections.append("Important Formulas")
    if has_adv_dis:
        included_sections.append("Advantages and Disadvantages")
    if important_technical_terms:
        included_sections.append("Important Technical Terms")
    if overall_summary:
        included_sections.append("Summary")
    if remember_points:
        included_sections.append("Important Points to Remember")

    notes_payload: Dict[str, Any] = {
        "topic_name": topic_name,
        "introduction": introduction,
        "important_concepts": important_concepts,
        "definitions": definitions,
        "key_points": key_points,
        "detailed_explanations": detailed_explanations,
        "examples": examples,
        "important_formulas": important_formulas,
        "advantages_and_disadvantages": adv_dis if has_adv_dis else None,
        "important_technical_terms": important_technical_terms,
        "summary": overall_summary,
        "important_points_to_remember": remember_points,
        "highlighted_keywords": keywords,
        "included_sections": included_sections,
        "sections_processed": len(sections),
    }

    markdown_text = _build_markdown_notes(notes_payload)

    return {
        "video_id": video_id,
        "title": title or topic_name,
        "is_educational": True,
        "confidence": detection["confidence"],
        "detected_categories": detection["detected_categories"],
        "message": detection["message"],
        "notes": notes_payload,
        "markdown": markdown_text,
    }
