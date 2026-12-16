"""ClinicalLens v4 -- medical RAG assistant (Streamlit + Groq). Single-file edition."""
from __future__ import annotations


# ===== config =====

import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

APP_NAME = "ClinicalLens"

# Groq model ids change over time -- check https://console.groq.com/docs/models
MODELS = [
    "openai/gpt-oss-120b",
   
]
DEFAULT_MODEL = MODELS[0]
FAST_MODEL = "llama-3.1-8b-instant"  # used for query rewriting and relevance grading

CHUNK_SIZE = 900      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
DEFAULT_TOP_K = 5
ANSWER_STYLES = ["Concise", "Standard", "Detailed"]
ANSWER_LANGUAGES = ["Same as question", "English", "Urdu"]
DEFAULT_MAX_QUESTIONS = 60  # per browser session; override with MAX_QUESTIONS_PER_SESSION
MIN_EVIDENCE = 0.12   # below this retrieval strength the LLM is not called

EXAMPLE_QUESTIONS = [
    "What are first-line drug classes for hypertension?",
    "When should metformin be avoided in type 2 diabetes?",
    "How is sepsis managed in the first hour?",
    "How is CURB-65 used to decide where to treat pneumonia?",
]


def get_secret(name: str, default: str = "") -> str:
    """Read a value from Streamlit secrets, falling back to environment variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, "") or default)


def max_questions() -> int:
    try:
        return max(1, int(get_secret("MAX_QUESTIONS_PER_SESSION", str(DEFAULT_MAX_QUESTIONS))))
    except ValueError:
        return DEFAULT_MAX_QUESTIONS


def get_api_key() -> str:
    """Read the Groq key from Streamlit secrets or the environment."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


# ===== sample knowledge base =====

SAMPLE_DOCS = {
    "community-acquired-pneumonia.md": """# Community-acquired pneumonia (demo summary)

Demo educational summary written for this project. It is NOT an official guideline; replace it with real guidelines for actual use.

## Diagnosis
Diagnosis combines compatible symptoms such as cough, fever, dyspnea, and pleuritic chest pain with new infiltrate on chest imaging. Assess oxygen saturation in all patients.

## Severity assessment with CURB-65
CURB-65 assigns one point each for Confusion, Urea above 7 mmol/L (BUN above 19 mg/dL), Respiratory rate of 30 or more, low Blood pressure (systolic below 90 or diastolic 60 or less), and age 65 or older. A score of 0 to 1 suggests outpatient treatment, a score of 2 suggests considering hospital admission, and a score of 3 or more indicates severe pneumonia that may need intensive care. Clinical judgment and social factors should override the score when appropriate.

## Outpatient antibiotics
For healthy adults without comorbidities, options include amoxicillin, doxycycline, or a macrolide where local pneumococcal resistance is low. For adults with comorbidities such as chronic heart, lung, liver, or kidney disease, diabetes, or alcoholism, use amoxicillin-clavulanate or a cephalosporin combined with a macrolide or doxycycline, or monotherapy with a respiratory fluoroquinolone.

## Duration
Treat for a minimum of 5 days and continue until the patient is clinically stable, meaning afebrile for 48 to 72 hours with no more than one sign of clinical instability.

## Follow-up
Reassess patients who do not improve within 48 to 72 hours for complications such as empyema, resistant organisms, or an alternative diagnosis.
""",
    "hypertension.md": """# Hypertension management (demo summary)

Demo educational summary written for this project. It is NOT an official guideline; replace it with real guidelines for actual use.

## Diagnosis and targets
Hypertension is commonly diagnosed when office blood pressure is persistently 140/90 mmHg or higher. Some guidelines, such as ACC/AHA, define stage 1 hypertension from 130/80 mmHg. Confirm with repeated readings or with home or ambulatory monitoring before starting long-term treatment.

## Lifestyle measures
Reduce sodium intake, follow a DASH-style diet, aim for at least 150 minutes of moderate aerobic activity per week, lose weight if overweight, and limit alcohol. These measures lower blood pressure and enhance the effect of medication.

## First-line drug classes
First-line options are thiazide or thiazide-like diuretics, ACE inhibitors, angiotensin receptor blockers (ARBs), and calcium channel blockers. In Black patients without heart failure or kidney disease, a thiazide-like diuretic or a calcium channel blocker is usually preferred as initial therapy. Do not combine an ACE inhibitor with an ARB. ACE inhibitors and ARBs are contraindicated in pregnancy.

## Monitoring
After starting an ACE inhibitor or ARB, check serum potassium and creatinine within one to two weeks. Reassess blood pressure control regularly and intensify therapy if the target is not reached.

## Hypertensive emergency
Blood pressure above 180/120 mmHg with signs of acute organ damage, such as encephalopathy, acute heart failure, or aortic dissection, is a hypertensive emergency and needs immediate treatment in a monitored setting.
""",
    "sepsis.md": """# Sepsis recognition and early management (demo summary)

Demo educational summary written for this project. It is NOT an official guideline; replace it with real guidelines for actual use.

## Definition
Sepsis is life-threatening organ dysfunction caused by a dysregulated host response to infection (Sepsis-3). Septic shock is sepsis with persistent hypotension requiring vasopressors to maintain a mean arterial pressure of 65 mmHg or higher and a serum lactate above 2 mmol/L despite adequate fluid resuscitation.

## Bedside screening
The qSOFA score assigns one point each for respiratory rate of 22 or more breaths per minute, altered mentation, and systolic blood pressure of 100 mmHg or less. A score of 2 or more suggests a higher risk of poor outcome and should prompt further assessment. qSOFA is a prompt, not a diagnostic test.

## First-hour actions
Measure serum lactate. Obtain blood cultures before antibiotics when this causes no significant delay. Start broad-spectrum intravenous antibiotics promptly, within one hour for suspected septic shock or when sepsis is likely. Identify and control the source of infection as soon as feasible.

## Fluids and vasopressors
For sepsis-induced hypotension or a lactate of 4 mmol/L or higher, an initial crystalloid volume of about 30 mL/kg is suggested within the first 3 hours. Norepinephrine is the first-line vasopressor, targeting a mean arterial pressure of 65 mmHg. Reassess volume status and perfusion frequently after the initial resuscitation.

## Reassessment
Repeat lactate if the initial value is elevated. De-escalate antimicrobials based on culture results and clinical response.
""",
    "type2-diabetes.md": """# Type 2 diabetes management (demo summary)

Demo educational summary written for this project. It is NOT an official guideline; replace it with real guidelines for actual use.

## Diagnosis
Diabetes is diagnosed by an HbA1c of 6.5% or higher, a fasting plasma glucose of 126 mg/dL or higher, a 2-hour glucose of 200 mg/dL or higher during an oral glucose tolerance test, or a random glucose of 200 mg/dL or higher with classic symptoms.

## Glycemic targets
A typical HbA1c target for many non-pregnant adults is below 7%. Targets should be individualized: less stringent for older adults, those with limited life expectancy, or those at high risk of hypoglycemia.

## Pharmacologic therapy
Metformin is usually the first-line medication unless contraindicated. For people with established atherosclerotic cardiovascular disease, heart failure, or chronic kidney disease, a GLP-1 receptor agonist or an SGLT2 inhibitor with proven benefit is recommended regardless of baseline HbA1c.

## Metformin safety
Metformin should not be started when eGFR is below 30 mL/min/1.73 m2. When eGFR falls between 30 and 45, reassess the benefit and consider a dose reduction. Hold metformin around iodinated contrast procedures in patients with reduced kidney function and in acute illness with dehydration or hypoperfusion.

## Monitoring and complications
Check HbA1c every 3 to 6 months. Perform a dilated retinal exam, urine albumin-to-creatinine ratio, and comprehensive foot exam at least annually.

## Hypoglycemia
For mild hypoglycemia in a conscious patient, give 15 to 20 grams of fast-acting carbohydrate, recheck glucose after 15 minutes, and repeat if still low.
""",
}


def sample_docs() -> list[tuple[str, bytes]]:
    return [(name, text.encode("utf-8")) for name, text in SAMPLE_DOCS.items()]


# ===== ingest =====

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int | None
    text: str


def read_document(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return a list of (page_number, text). Page is None for plain text."""
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
        return pages
    if ext in {".txt", ".md"}:
        return [(None, data.decode("utf-8", errors="ignore"))]
    return []


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph/sentence-aware splitter with character overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        pieces = re.split(r"(?<=[.!?])\s+", para) if len(para) > size else [para]
        for piece in pieces:
            if buf and len(buf) + len(piece) + 1 > size:
                chunks.append(buf.strip())
                tail = buf[-overlap:] if overlap else ""
                buf = tail[tail.find(" ") + 1 :] if " " in tail else tail
            buf = f"{buf}\n{piece}" if buf else piece
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def build_chunks(
    docs: list[tuple[str, bytes]], size: int, overlap: int
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for name, data in docs:
        for page, text in read_document(name, data):
            for piece in split_text(clean_text(text), size, overlap):
                chunks.append(Chunk(len(chunks), name, page, piece))
    return chunks


def load_directory(directory: Path) -> list[tuple[str, bytes]]:
    docs = []
    if directory.exists():
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                docs.append((path.name, path.read_bytes()))
    return docs


# ===== retriever =====

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # TF-IDF cosine similarity (0-1), used for confidence


class Retriever:
    K1, B, RRF_K = 1.5, 0.75, 60

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._counts = CountVectorizer(stop_words="english")
        self._matrix = None
        if chunks:
            texts = [c.text for c in chunks]
            self._matrix = self._tfidf.fit_transform(texts)
            tf = self._counts.fit_transform(texts).tocsc()
            self._tf = tf
            self._dl = np.asarray(tf.sum(axis=1)).ravel().astype(float)
            self._avgdl = max(float(self._dl.mean()), 1.0)
            df = np.asarray((tf > 0).sum(axis=0)).ravel()
            self._idf = np.log((len(chunks) - df + 0.5) / (df + 0.5) + 1.0)

    def _bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        norm = self.K1 * (1 - self.B + self.B * self._dl / self._avgdl)
        for j in self._counts.transform([query]).indices:
            col = self._tf[:, j].toarray().ravel()
            scores += self._idf[j] * col * (self.K1 + 1) / (col + norm)
        return scores

    def search(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.03,
        sources: list[str] | None = None,
        mode: str = "hybrid",
    ) -> list[Hit]:
        """mode: "hybrid" (default), "tfidf" or "bm25" (the last two are for evaluation)."""
        if self._matrix is None or not query.strip():
            return []
        cos = cosine_similarity(self._tfidf.transform([query]), self._matrix).ravel()
        bm = self._bm25(query)

        allowed = np.ones(len(self.chunks), dtype=bool)
        if sources:
            wanted = set(sources)
            allowed = np.array([c.source in wanted for c in self.chunks])
        if not allowed.any():
            return []
        if mode == "tfidf":
            cand = np.where(allowed & (cos >= min_score))[0]
            best = [int(i) for i in cand[np.argsort(-cos[cand], kind="stable")][:k]]
            return [Hit(self.chunks[i], float(cos[i])) for i in best]
        if mode == "bm25":
            cand = np.where(allowed & (bm > 0))[0]
            best = [int(i) for i in cand[np.argsort(-bm[cand], kind="stable")][:k]]
            return [Hit(self.chunks[i], float(cos[i])) for i in best]

        bm_max = bm[allowed].max()
        bm_cut = 0.6 * bm_max if bm_max > 0 else np.inf

        candidates = np.where(allowed & ((cos >= min_score) | (bm >= bm_cut)))[0]
        if len(candidates) == 0:
            return []

        def ranks(values: np.ndarray) -> dict[int, int]:
            order = candidates[np.argsort(-values[candidates], kind="stable")]
            return {int(i): pos + 1 for pos, i in enumerate(order)}

        rank_cos, rank_bm = ranks(cos), ranks(bm)
        fused = {
            int(i): 1 / (self.RRF_K + rank_cos[int(i)]) + 1 / (self.RRF_K + rank_bm[int(i)])
            for i in candidates
        }
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], float(cos[i])) for i in best]


def retrieval_confidence(hits: list[Hit]) -> float:
    """Heuristic 0-1 score from the strength of the top matches.

    TF-IDF cosine similarity for a good match is usually ~0.2-0.4, so the
    mean of the top 3 scores is scaled by 0.30 and capped at 1.
    """
    if not hits:
        return 0.0
    top = [h.score for h in hits[:3]]
    return float(min(1.0, (sum(top) / len(top)) / 0.30))


def query_terms(query: str, limit: int = 8) -> list[str]:
    """Meaningful words from the question, used to highlight source snippets."""
    terms: list[str] = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", query.lower()):
        if word not in ENGLISH_STOP_WORDS and word not in terms:
            terms.append(word)
    return terms[:limit]


# ===== safety =====

import re

PII_PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone number": re.compile(
        r"(?:\+\d[\d\s().-]{8,}\d)|(?<!\d)\d{10,13}(?!\d)|(?<!\d)\d{3,4}[-\s]\d{7}(?!\d)"
    ),
    "national ID": re.compile(r"(?<!\d)\d{5}-\d{7}-\d(?!\d)"),
    "medical record number": re.compile(r"\b(?:MRN|patient\s*id|mr\s*#)[\s:#-]*\w+", re.I),
}


def detect_pii(text: str) -> list[str]:
    """Return the kinds of personal identifiers found in ``text`` (empty if none)."""
    return [label for label, pattern in PII_PATTERNS.items() if pattern.search(text)]


# ===== llm =====

import json
import re

from groq import Groq


SYSTEM_PROMPT = """You are a clinical knowledge assistant for healthcare professionals.
Answer ONLY using the numbered context passages provided. Never use outside knowledge.

Rules:
- Cite every factual statement with its passage number, like [1] or [2][3].
- If the context does not contain enough information, say so clearly.
- Be precise and use clinical language.
- Do not give patient-specific orders; present evidence and guideline content.

Respond with a single JSON object with exactly these keys:
{
  "answer": "markdown answer with inline [n] citations",
  "confidence": <integer 0-100: how completely the passages support your answer; stay below 60 if they only partly address the question>,
  "limitations": "one short sentence on gaps or caveats, or an empty string",
  "follow_ups": ["up to 3 short follow-up questions a clinician might ask next that these passages could plausibly answer"]
}"""

STYLE_HINTS = {
    "Concise": "Style: be brief, at most 120 words, using short bullets.",
    "Standard": "",
    "Detailed": "Style: give a thorough answer with short headings and bullet points.",
}

LANGUAGE_HINTS = {
    "Same as question": "Language: reply in the same language as the question. Keep drug names, "
    "numbers, units and abbreviations in English.",
    "English": "Language: reply in English.",
    "Urdu": "Language: reply in Urdu using Urdu script. Keep drug names, numbers, units and "
    "abbreviations in English.",
}

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        page = f", p.{hit.chunk.page}" if hit.chunk.page else ""
        blocks.append(f"[{i}] (Source: {hit.chunk.source}{page})\n{hit.chunk.text}")
    return "\n\n".join(blocks)


def extract_citations(answer: str, n_passages: int) -> tuple[str, list[int], bool]:
    """Return (answer without invalid citations, valid cited numbers, had_invalid)."""
    valid: set[int] = set()
    invalid = False

    def repl(match: re.Match) -> str:
        nonlocal invalid
        nums = [int(x) for x in re.split(r"\s*,\s*", match.group(1))]
        good = [n for n in nums if 1 <= n <= n_passages]
        valid.update(good)
        if len(good) == len(nums):
            return match.group(0)
        invalid = True
        return "[" + ", ".join(map(str, good)) + "]" if good else ""

    return CITE_RE.sub(repl, answer), sorted(valid), invalid


def _parse(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {"answer": raw, "confidence": 40}


def ask_llm(
    api_key: str,
    model: str,
    question: str,
    hits: list[Hit],
    history: list[dict] | None = None,
    style: str = "Standard",
    language: str = "Same as question",
) -> dict:
    client = Groq(api_key=api_key)
    system = f"{SYSTEM_PROMPT}\n\n{STYLE_HINTS.get(style, '')}\n{LANGUAGE_HINTS.get(language, '')}".strip()
    messages = [{"role": "system", "content": system}]
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append(
        {
            "role": "user",
            "content": f"Context passages:\n\n{build_context(hits)}\n\nQuestion: {question}",
        }
    )
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
        max_tokens=1400,
        response_format={"type": "json_object"},
    )
    data = _parse(response.choices[0].message.content or "")

    try:
        llm_conf = max(0, min(100, int(data.get("confidence", 40)))) / 100
    except (TypeError, ValueError):
        llm_conf = 0.4

    answer, cited, had_invalid = extract_citations(str(data.get("answer", "")).strip(), len(hits))
    notes = [str(data.get("limitations", "") or "").strip()]
    if not cited:
        llm_conf *= 0.6
        notes.append("The answer cites no source passages, so treat it with caution.")
    if had_invalid:
        llm_conf *= 0.85
        notes.append("Some citations pointed to passages that were not provided and were removed.")

    follow_ups = [
        q.strip()[:140]
        for q in (data.get("follow_ups") or [])
        if isinstance(q, str) and q.strip()
    ][:3]

    return {
        "answer": answer,
        "llm_confidence": llm_conf,
        "used_sources": cited,
        "limitations": " ".join(n for n in notes if n),
        "follow_ups": follow_ups,
    }


def _json_chat(client: Groq, model: str, system: str, user: str, max_tokens: int = 250) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    return _parse(response.choices[0].message.content or "")


REWRITE_PROMPT = """Rewrite the user's question as a compact search query for a corpus of clinical \
guidelines. Convert lay wording to clinical terminology and add common synonyms and \
abbreviations (for example "high blood pressure" -> hypertension, "sugar" -> glucose HbA1c). \
If the question is not in English, translate it to English first. Keep it under 25 words. Respond with JSON: {"query": "..."}"""

GRADE_PROMPT = """You grade search results for a clinical question. For each numbered passage give an \
integer relevance: 3 = directly answers the question, 2 = partly relevant, 1 = only loosely \
related, 0 = irrelevant. Respond with JSON: {"scores": [<one integer per passage, in order>]}"""


def rewrite_query(api_key: str, model: str, question: str) -> str:
    """Expand a question into clinical terms; falls back to the original on any error."""
    try:
        data = _json_chat(Groq(api_key=api_key), model, REWRITE_PROMPT, question)
        rewritten = str(data.get("query", "")).strip()
        return rewritten[:300] if rewritten else question
    except Exception:
        return question


def grade_passages(api_key: str, model: str, question: str, hits: list[Hit]) -> list[int]:
    """Relevance 0-3 per passage; falls back to 2 (keep) for all on any error."""
    try:
        listing = "\n\n".join(f"[{i}] {h.chunk.text[:350]}" for i, h in enumerate(hits, start=1))
        data = _json_chat(
            Groq(api_key=api_key), model, GRADE_PROMPT, f"Question: {question}\n\nPassages:\n{listing}"
        )
        scores = [max(0, min(3, int(x))) for x in data.get("scores", [])]
        if len(scores) == len(hits):
            return scores
    except Exception:
        pass
    return [2] * len(hits)


def combine_confidence(retrieval: float, llm: float) -> float:
    """Blend retrieval strength (40%) with the model's self-assessment (60%)."""
    return round(0.4 * retrieval + 0.6 * llm, 3)


def confidence_label(score: float) -> tuple[str, str]:
    if score >= 0.75:
        return "High", "high"
    if score >= 0.5:
        return "Moderate", "mid"
    return "Low", "low"


# ===== pipeline =====

from dataclasses import dataclass, field



def mostly_non_latin(text: str) -> bool:
    """True when most letters are outside the Latin alphabet (e.g. Urdu, Arabic script)."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(ord(c) > 0x024F for c in letters) / len(letters) > 0.3


@dataclass
class Retrieval:
    hits: list[Hit]                     # passages judged relevant
    confidence: float                   # 0-1 evidence strength
    rewritten: str | None = None        # query actually searched (smart mode)
    closest: list[Hit] = field(default_factory=list)  # shown when nothing was relevant


def retrieve(
    retriever: Retriever,
    api_key: str,
    fast_model: str,
    question: str,
    k: int,
    sources: list[str] | None,
    smart: bool,
) -> Retrieval:
    translate = mostly_non_latin(question)
    if not (smart or translate):
        hits = retriever.search(question, k=k, sources=sources)
        return Retrieval(hits, retrieval_confidence(hits))

    rewritten = rewrite_query(api_key, fast_model, question)
    merged = rewritten if translate else (question if rewritten == question else f"{question} {rewritten}")
    candidates = retriever.search(merged, k=k + 3, sources=sources)
    if not candidates:
        return Retrieval([], 0.0, rewritten)

    grades = grade_passages(api_key, fast_model, rewritten if translate else question, candidates)
    kept = [(h, g) for h, g in zip(candidates, grades) if g >= 2][:k]
    if not kept:
        return Retrieval([], 0.0, rewritten, closest=candidates[:3])

    hits = [h for h, _ in kept]
    relevance = sum(g for _, g in kept) / (3 * len(kept))
    return Retrieval(hits, 0.5 * retrieval_confidence(hits) + 0.5 * relevance, rewritten)


# ===== compare =====

from groq import Groq


COMPARE_PROMPT = """You compare two clinical documents using ONLY the labelled passages provided.
Passages from document A are labelled [A1], [A2], ... and from document B [B1], [B2], ...
Never use outside knowledge. Cite passage labels inside the text.

Respond with a single JSON object:
{
  "summary": "2-3 sentences on how the documents relate on this question",
  "agreements": ["points both documents support, with citations"],
  "differences": [{"topic": "short topic", "a": "what document A says [A1]", "b": "what document B says [B1]"}],
  "gaps": "one sentence on anything one document does not cover, or an empty string"
}
If a document has nothing relevant, say so in its cells. Use at most 6 differences."""


def _context(label: str, name: str, hits) -> str:
    if not hits:
        return f"Document {label} ({name}): no relevant passages found."
    blocks = [f"[{label}{i}] {h.chunk.text}" for i, h in enumerate(hits, start=1)]
    return f"Document {label} ({name}):\n" + "\n\n".join(blocks)


def compare_documents(
    retriever: Retriever,
    api_key: str,
    fast_model: str,
    model: str,
    question: str,
    doc_a: str,
    doc_b: str,
    k: int = 3,
) -> dict:
    rewritten = rewrite_query(api_key, fast_model, question)
    query = question if rewritten == question else f"{question} {rewritten}"
    hits_a = retriever.search(query, k=k, sources=[doc_a])
    hits_b = retriever.search(query, k=k, sources=[doc_b])
    result = {
        "summary": "", "agreements": [], "differences": [], "gaps": "",
        "hits_a": hits_a, "hits_b": hits_b,
        "query": rewritten if rewritten != question else "",
    }
    if not hits_a and not hits_b:
        result["summary"] = "Neither document has passages relevant to this question."
        return result

    user = (
        f"Question: {question}\n\n{_context('A', doc_a, hits_a)}\n\n{_context('B', doc_b, hits_b)}"
    )
    response = Groq(api_key=api_key).chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": COMPARE_PROMPT}, {"role": "user", "content": user}],
        temperature=0.1,
        max_tokens=1500,
        response_format={"type": "json_object"},
    )
    data = _parse(response.choices[0].message.content or "")
    result["summary"] = str(data.get("summary") or data.get("answer") or "").strip()
    result["agreements"] = [str(x) for x in (data.get("agreements") or []) if str(x).strip()][:8]
    result["differences"] = [
        {"topic": str(d.get("topic", "")), "a": str(d.get("a", "")), "b": str(d.get("b", ""))}
        for d in (data.get("differences") or [])
        if isinstance(d, dict)
    ][:6]
    result["gaps"] = str(data.get("gaps") or "").strip()
    return result


# ===== evaluate =====

MODES = {"tfidf": "TF-IDF only", "bm25": "BM25 only", "hybrid": "Hybrid (TF-IDF + BM25)"}

DEFAULT_QUESTIONS = [
    ("What blood pressure level counts as a hypertensive emergency?", "hypertension.md"),
    ("Which drugs should not be combined for high blood pressure?", "hypertension.md"),
    ("Which BP medicines are unsafe during pregnancy?", "hypertension.md"),
    ("What diet and exercise help lower blood pressure?", "hypertension.md"),
    ("What HbA1c value confirms diabetes?", "type2-diabetes.md"),
    ("At what kidney function is metformin not allowed?", "type2-diabetes.md"),
    ("How should low blood sugar be treated in a conscious patient?", "type2-diabetes.md"),
    ("Which diabetes drugs protect the heart and kidneys?", "type2-diabetes.md"),
    ("How often are diabetic eye and foot exams needed?", "type2-diabetes.md"),
    ("What does qSOFA measure?", "sepsis.md"),
    ("Which vasopressor is first choice in septic shock?", "sepsis.md"),
    ("How much IV fluid is given for sepsis with low blood pressure?", "sepsis.md"),
    ("When should blood cultures be taken relative to antibiotics?", "sepsis.md"),
    ("What score decides if pneumonia needs hospital admission?", "community-acquired-pneumonia.md"),
    ("How many days of antibiotics for pneumonia?", "community-acquired-pneumonia.md"),
    ("Which antibiotics suit a healthy adult with a chest infection?", "community-acquired-pneumonia.md"),
    ("What if a pneumonia patient is not improving after two days?", "community-acquired-pneumonia.md"),
]


def parse_questions(text: str) -> list[dict]:
    """Parse lines of the form ``question | document-name``."""
    rows = []
    for line in text.splitlines():
        if "|" in line:
            question, source = line.rsplit("|", 1)
            if question.strip() and source.strip():
                rows.append({"question": question.strip(), "source": source.strip()})
    return rows


def evaluate(retriever: Retriever, questions: list[dict], k: int = 3) -> tuple[list[dict], list[dict]]:
    """Return (summary per method, per-question rank of the expected document)."""
    per_question, ranks = [], {m: [] for m in MODES}
    for q in questions:
        row = {"Question": q["question"], "Expected": q["source"]}
        for mode, label in MODES.items():
            hits = retriever.search(q["question"], k=10, mode=mode)
            rank = next((i for i, h in enumerate(hits, 1) if h.chunk.source == q["source"]), None)
            ranks[mode].append(rank)
            row[label] = rank if rank else "-"
        per_question.append(row)

    n = max(len(questions), 1)
    summary = []
    for mode, label in MODES.items():
        r = ranks[mode]
        summary.append({
            "Method": label,
            "Hit@1": sum(1 for x in r if x == 1) / n,
            f"Hit@{k}": sum(1 for x in r if x and x <= k) / n,
            "MRR": sum(1 / x for x in r if x) / n,
        })
    return summary, per_question


# ===== export =====

from datetime import datetime



def conversation_to_markdown(messages: list[dict], title: str = "ClinicalLens conversation") -> str:
    lines = [f"# {title}", "", f"_Exported {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        if m["role"] == "user":
            lines += [f"## Q: {m['content']}", ""]
            continue
        lines += [m["content"], ""]
        if m.get("hits") is None:
            continue
        if m.get("confidence", 0) > 0:
            label, _ = confidence_label(m["confidence"])
            lines += [f"**Confidence:** {label} ({round(m['confidence'] * 100)}%)", ""]
        if m.get("limitations"):
            lines += [f"_Note: {m['limitations']}_", ""]
        if m["hits"]:
            lines.append("**Sources**")
            for i, h in enumerate(m["hits"], start=1):
                page = f", p.{h['page']}" if h.get("page") else ""
                cited = " (cited)" if i in m.get("used_sources", []) else ""
                lines.append(f"- [{i}] {h['source']}{page}{cited}")
            lines.append("")
    lines += ["---", "> Clinical decision support only. Verify against the original sources.", ""]
    return "\n".join(lines)


# ===== pdf export =====

import re
from datetime import datetime

from fpdf import FPDF


_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
    "\u2022": "-", "\u2026": "...", "\u2265": ">=", "\u2264": "<=", "\u2192": "->", "\u00b5": "u",
    "\u2248": "~", "\u00d7": "x",
}


def _t(text: str) -> str:
    """Make text safe for the built-in Latin-1 PDF fonts and strip Markdown marks."""
    for old, new in _REPLACEMENTS.items():
        text = text.replace(old, new)
    text = re.sub(r"[*_`]{1,3}", "", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    return text.encode("latin-1", "replace").decode("latin-1")


_SKIPPED = "(Text in a non-Latin script is omitted in the PDF. Use the Markdown export for the full text.)"


def _safe(text: str) -> str:
    cleaned = text
    for old, new in _REPLACEMENTS.items():
        cleaned = cleaned.replace(old, new)
    if any(c.isalpha() and ord(c) > 255 for c in cleaned):
        return _SKIPPED
    return text


def conversation_to_pdf(messages: list[dict], title: str = "ClinicalLens report") -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def line(text: str, size: int = 10, style: str = "", color=(30, 42, 61), gap: float = 5.5) -> None:
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(0, gap, _t(text), new_x="LMARGIN", new_y="NEXT")

    line(title, 18, "B", (11, 60, 93), 9)
    line(f"Exported {datetime.now():%Y-%m-%d %H:%M}", 9, "", (91, 114, 133))
    pdf.ln(3)

    for m in messages:
        if m["role"] == "user":
            pdf.ln(2)
            line(f"Q: {_safe(m['content'])}", 11, "B", (11, 60, 93), 6)
            continue
        line(_safe(m["content"]), 10)
        if m.get("hits") is None:
            continue
        if m.get("confidence", 0) > 0:
            label, _ = confidence_label(m["confidence"])
            line(f"Confidence: {label} ({round(m['confidence'] * 100)}%)", 9, "B", (10, 122, 95))
        if m.get("limitations"):
            line(f"Note: {m['limitations']}", 9, "I", (122, 90, 0))
        for i, h in enumerate(m["hits"], start=1):
            page = f", p.{h['page']}" if h.get("page") else ""
            cited = " (cited)" if i in m.get("used_sources", []) else ""
            line(f"[{i}] {h['source']}{page}{cited}", 8, "", (91, 114, 133), 4.5)
        pdf.ln(2)

    pdf.ln(4)
    line("Clinical decision support only. Verify against the original sources.", 8, "I", (122, 90, 0))
    return bytes(pdf.output())


# ===== memory =====

import json
import re
import shutil
import time
from pathlib import Path


BASE = ROOT / "data"


def safe_name(value: str, default: str = "default") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", (value or "").strip()).strip("-")[:40]
    return cleaned or default


def _chat_dir(profile: str) -> Path:
    path = BASE / "memory" / safe_name(profile)
    path.mkdir(parents=True, exist_ok=True)
    return path


def library_dir(profile: str) -> Path:
    path = BASE / "library" / safe_name(profile)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------ conversations
def new_chat_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _title(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            text = m["content"].strip().replace("\n", " ")
            return text[:46] + ("…" if len(text) > 46 else "")
    return "New chat"


def save_chat(profile: str, chat_id: str, messages: list[dict]) -> None:
    if not messages:
        return
    payload = {
        "id": chat_id,
        "title": _title(messages),
        "updated": time.time(),
        "messages": messages,
    }
    path = _chat_dir(profile) / f"{safe_name(chat_id)}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_chat(profile: str, chat_id: str) -> list[dict]:
    path = _chat_dir(profile) / f"{safe_name(chat_id)}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["messages"]
    except (OSError, ValueError, KeyError):
        return []


def list_chats(profile: str) -> list[dict]:
    chats = []
    for path in _chat_dir(profile).glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            chats.append({"id": data["id"], "title": data["title"], "updated": data["updated"]})
        except (OSError, ValueError, KeyError):
            continue
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def delete_chat(profile: str, chat_id: str) -> None:
    (_chat_dir(profile) / f"{safe_name(chat_id)}.json").unlink(missing_ok=True)


def clear_profile(profile: str) -> None:
    shutil.rmtree(_chat_dir(profile), ignore_errors=True)


# ---------------------------------------------------------------- documents
def save_library_file(profile: str, name: str, data: bytes) -> None:
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return
    target = library_dir(profile) / f"{safe_name(Path(name).stem, 'document')}{ext}"
    if not target.exists() or target.stat().st_size != len(data):
        target.write_bytes(data)


def list_library(profile: str) -> list[str]:
    return sorted(p.name for p in library_dir(profile).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)


def delete_library_file(profile: str, name: str) -> None:
    (library_dir(profile) / Path(name).name).unlink(missing_ok=True)


# ===== app =====


import hashlib
import hmac
import html
import re
import sys
from pathlib import Path

import streamlit as st



st.set_page_config(
    page_title=APP_NAME, page_icon="🩺", layout="wide", initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 1080px;}
.hero {background: linear-gradient(135deg, #0B3C5D 0%, #0F9D8A 100%); border-radius: 22px;
  padding: 30px 34px; color: #fff; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(11,60,93,.18);}
.hero h1 {color:#fff; font-size: 2rem; margin: 0 0 6px 0; letter-spacing:-.5px;}
.hero p {color: rgba(255,255,255,.88); margin: 0; font-size: 1.02rem;}
.pill {display:inline-block; background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
  padding: 3px 12px; border-radius: 999px; font-size:.78rem; margin: 12px 8px 0 0;}
.stat {background:#fff; border:1px solid #E3ECF2; border-radius:16px; padding:14px 18px;}
.stat .n {font-size:1.6rem; font-weight:700; color:#0B3C5D; line-height:1.1;}
.stat .l {font-size:.78rem; color:#5B7285; text-transform:uppercase; letter-spacing:.06em;}
.conf {background:#fff; border:1px solid #E3ECF2; border-radius:14px; padding:12px 16px; margin-top:10px;}
.conf-head {display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;}
.conf-pct {font-weight:700; color:#0B3C5D;}
.badge {font-size:.78rem; font-weight:600; padding:3px 11px; border-radius:999px;}
.badge.high {background:#DDF5EE; color:#0A7A5F;}
.badge.mid {background:#FFF1D6; color:#9A6200;}
.badge.low {background:#FDE3E3; color:#B42318;}
.bar {height:8px; background:#EAF0F5; border-radius:999px; overflow:hidden;}
.fill {height:100%; border-radius:999px;}
.fill.high {background:linear-gradient(90deg,#0F9D8A,#35C9A8);}
.fill.mid {background:linear-gradient(90deg,#F5A524,#FFC857);}
.fill.low {background:linear-gradient(90deg,#E5484D,#F28B82);}
.split {font-size:.78rem; color:#5B7285; margin-top:8px;}
.src {background:#fff; border:1px solid #E3ECF2; border-left:4px solid #C9D8E3; border-radius:12px;
  padding:12px 14px; margin-bottom:10px;}
.src.cited {border-left-color:#0F9D8A;}
.src-head {display:flex; justify-content:space-between; font-size:.84rem; font-weight:600; color:#0B3C5D;}
.src-meta {font-weight:500; color:#5B7285;}
.src-text {font-size:.86rem; color:#3B5266; margin-top:6px; line-height:1.5;}
.src-text mark {background:#FFF1B8; color:inherit; padding:0 2px; border-radius:3px;}
.tag {background:#DDF5EE; color:#0A7A5F; font-size:.68rem; padding:2px 8px; border-radius:999px; margin-left:8px;}
.disclaimer {background:#FFF8E6; border:1px solid #F3DFA2; color:#7A5A00; border-radius:12px;
  padding:10px 14px; font-size:.82rem; margin-top:22px;}
section[data-testid="stSidebar"] {border-right: 1px solid #E3ECF2;}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {unicode-bidi: plaintext; text-align: start;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- state
st.session_state.setdefault("messages", [])
st.session_state.setdefault("answered", 0)
st.session_state.setdefault("chat_id", new_chat_id())
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("asked_total", 0)


def check_access() -> None:
    """Optional access-code gate: set APP_PASSWORD in secrets to protect your API quota."""
    expected = get_secret("APP_PASSWORD")
    if not expected or st.session_state.get("authed"):
        return
    st.markdown(
        '<div class="hero"><h1>🩺 ClinicalLens</h1><p>Enter the access code to continue.</p></div>',
        unsafe_allow_html=True,
    )
    with st.form("access_gate"):
        code = st.text_input("Access code", type="password")
        submitted = st.form_submit_button("Enter")
    if submitted:
        if hmac.compare_digest(code.encode(), expected.encode()):
            st.session_state["authed"] = True
            st.rerun()
        st.error("Incorrect access code.")
    st.stop()


check_access()
MAX_QUESTIONS = max_questions()


def queue_question(text: str) -> None:
    st.session_state["pending"] = text


def new_chat() -> None:
    st.session_state["messages"] = []
    st.session_state["answered"] = 0
    st.session_state["chat_id"] = new_chat_id()


def open_chat(chat_id: str) -> None:
    msgs = load_chat(st.session_state["active_profile"], chat_id)
    st.session_state["messages"] = msgs
    st.session_state["answered"] = sum(m["role"] == "assistant" for m in msgs)
    st.session_state["chat_id"] = chat_id


def remove_chat(chat_id: str) -> None:
    delete_chat(st.session_state["active_profile"], chat_id)
    if chat_id == st.session_state["chat_id"]:
        new_chat()


def remove_document(name: str) -> None:
    delete_library_file(st.session_state["active_profile"], name)


@st.cache_resource(show_spinner="Indexing documents…")
def build_index(signature: str, _docs: list[tuple[str, bytes]]) -> Retriever:
    return Retriever(build_chunks(_docs, CHUNK_SIZE, CHUNK_OVERLAP))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🩺 ClinicalLens")
    st.caption("Evidence-based answers with citations and confidence scores.")
    view = st.radio(
        "View", ["💬 Chat", "⚖️ Compare", "📊 Evaluation"], horizontal=True, label_visibility="collapsed"
    )

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password", help="Get one at console.groq.com")

    model = st.selectbox("Model", MODELS, index=0)
    style = st.selectbox("Answer style", ANSWER_STYLES, index=1)
    language = st.selectbox("Answer language", ANSWER_LANGUAGES, index=0)
    top_k = st.slider("Passages to retrieve", 2, 8, DEFAULT_TOP_K)
    smart = st.toggle(
        "Smart retrieval", value=True,
        help="Rewrites your question into clinical terms and filters out irrelevant passages with "
        "the fast model (adds 1-2 quick API calls).",
    )

    st.divider()
    profile = safe_name(
        st.text_input(
            "Profile name",
            value="default",
            help="Your saved chats and documents are stored under this name. "
            "It separates workspaces; it is not a password.",
        )
    )
    if st.session_state.get("active_profile") != profile:
        st.session_state["active_profile"] = profile
        saved = list_chats(profile)
        open_chat(saved[0]["id"]) if saved else new_chat()

    save_chats = st.toggle("Save conversations", value=True)
    remember_docs = st.toggle("Remember uploaded documents", value=True)
    use_sample = st.toggle("Include sample knowledge base", value=True)
    uploads = st.file_uploader(
        "Upload guidelines, papers or protocols",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
    )
    if uploads and remember_docs:
        for f in uploads:
            save_library_file(profile, f.name, f.getvalue())
        st.session_state["uploader_key"] += 1
        st.rerun()

    library = list_library(profile)
    if library:
        with st.expander(f"📁 Saved documents ({len(library)})"):
            for name in library:
                row = st.columns([5, 1])
                row[0].caption(name)
                row[1].button("🗑", key=f"rm_{name}", on_click=remove_document, args=(name,))

    filter_box = st.container()  # filled once the index is built

    st.divider()
    st.markdown("#### 💬 Conversations")
    st.button("➕ New chat", width="stretch", on_click=new_chat)
    for chat in list_chats(profile)[:12]:
        row = st.columns([5, 1])
        mark = "● " if chat["id"] == st.session_state["chat_id"] else ""
        row[0].button(
            mark + chat["title"], key=f"open_{chat['id']}", on_click=open_chat,
            args=(chat["id"],), width="stretch",
        )
        row[1].button("🗑", key=f"del_{chat['id']}", on_click=remove_chat, args=(chat["id"],))
    export_box = st.container()  # filled at the end of the run

docs: list[tuple[str, bytes]] = sample_docs() if use_sample else []
if remember_docs:
    docs += load_directory(library_dir(profile))
else:
    docs += [(f.name, f.getvalue()) for f in uploads or []]

signature = hashlib.sha1(b"".join(n.encode() + d for n, d in docs)).hexdigest()
retriever = build_index(signature, docs)

all_sources = sorted({c.source for c in retriever.chunks})
with filter_box:
    chosen_sources = st.multiselect(
        "Search in", all_sources, default=all_sources,
        help="Limit answers to specific documents. Leave all selected to search everything.",
    )
active_sources = chosen_sources or all_sources

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="hero"><h1>🩺 ClinicalLens</h1>'
    "<p>Evidence-based answers from clinical guidelines, research papers and treatment "
    "protocols, with citations and confidence scores.</p>"
    '<span class="pill">📚 Cited sources</span><span class="pill">🎯 Confidence scores</span>'
    '<span class="pill">🔎 Hybrid + smart search</span><span class="pill">🌐 English &amp; اردو</span><span class="pill">⚡ Powered by Groq</span></div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
for col, number, label in [
    (c1, len(all_sources), "Documents"),
    (c2, len(retriever.chunks), "Indexed passages"),
    (c3, st.session_state["answered"], "Questions answered"),
]:
    col.markdown(
        f'<div class="stat"><div class="n">{number}</div><div class="l">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")


# ---------------------------------------------------------------- rendering
def highlight(text: str, terms: list[str]) -> str:
    safe = html.escape(text)
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\w*", re.I)
    return pattern.sub(r"<mark>\g<0></mark>", safe)


def confidence_html(msg: dict) -> str:
    score = msg["confidence"]
    label, cls = confidence_label(score)
    pct = int(round(score * 100))
    return (
        f'<div class="conf"><div class="conf-head"><span class="badge {cls}">{label} confidence</span>'
        f'<span class="conf-pct">{pct}%</span></div>'
        f'<div class="bar"><div class="fill {cls}" style="width:{pct}%"></div></div>'
        f'<div class="split">Retrieval match {int(msg["retrieval"] * 100)}% · '
        f'Model assessment {int(msg["llm"] * 100)}%</div></div>'
    )


def sources_html(msg: dict, prefix: str = "") -> str:
    terms = msg.get("terms", [])
    out = []
    for i, hit in enumerate(msg["hits"], start=1):
        cited = i in msg["used_sources"]
        page = f" · p.{hit['page']}" if hit["page"] else ""
        snippet = highlight(hit["text"][:380], terms) + ("…" if len(hit["text"]) > 380 else "")
        tag = '<span class="tag">cited</span>' if cited else ""
        out.append(
            f'<div class="src{" cited" if cited else ""}"><div class="src-head">'
            f'<span>[{prefix}{i}] {html.escape(hit["source"])}{page}{tag}</span>'
            f'<span class="src-meta">relevance {int(hit["score"] * 100)}%</span></div>'
            f'<div class="src-text">{snippet}</div></div>'
        )
    return "".join(out)


def render(msg: dict, idx: int = -1, show_followups: bool = False) -> None:
    with st.chat_message(msg["role"], avatar="🧑‍⚕️" if msg["role"] == "user" else "🩺"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("hits") is not None:
            if msg.get("limitations"):
                st.caption(f"⚠️ {msg['limitations']}")
            if msg["confidence"] > 0:
                st.markdown(confidence_html(msg), unsafe_allow_html=True)
            if msg.get("rewritten"):
                st.caption(f"🔎 Searched for: {msg['rewritten']}")
            if msg["hits"]:
                with st.expander(f"📚 Sources ({len(msg['hits'])})"):
                    st.markdown(sources_html(msg), unsafe_allow_html=True)
            if show_followups and msg.get("follow_ups"):
                st.caption("Suggested follow-ups")
                for j, q in enumerate(msg["follow_ups"]):
                    st.button(
                        q, key=f"fu_{st.session_state['chat_id']}_{idx}_{j}",
                        on_click=queue_question, args=(q,),
                    )


# ---------------------------------------------------------------- evaluation
def hit_dicts(hits) -> list[dict]:
    return [
        {"source": h.chunk.source, "page": h.chunk.page, "text": h.chunk.text, "score": h.score}
        for h in hits
    ]


def evaluation_view() -> None:
    st.subheader("📊 Retrieval evaluation")
    st.caption(
        "Checks whether the right document is retrieved for each test question. Runs locally with "
        "no API calls. One test per line: `question | document-name`. This measures retrieval only, "
        "not answer quality."
    )
    default = "\n".join(f"{q} | {src}" for q, src in DEFAULT_QUESTIONS)
    text = st.text_area("Test questions", default, height=240)
    k = st.slider("k (for Hit@k)", 1, 5, 3)
    if st.button("Run evaluation", type="primary"):
        questions = parse_questions(text)
        unknown = sorted({q["source"] for q in questions} - set(all_sources))
        if not questions:
            st.warning("Add at least one line in the form `question | document-name`.")
        else:
            if unknown:
                st.warning(f"These documents are not in the knowledge base: {', '.join(unknown)}")
            summary, rows = evaluate(retriever, questions, k)
            st.markdown("**Summary** (higher is better)")
            st.dataframe(
                [{**r, **{c: f"{r[c]:.0%}" for c in r if c.startswith("Hit")}, "MRR": f"{r['MRR']:.2f}"}
                 for r in summary],
                hide_index=True, width="stretch",
            )
            st.markdown("**Rank of the expected document per question** (1 = best, - = not in top 10)")
            st.dataframe(rows, hide_index=True, width="stretch")


def compare_view() -> None:
    st.subheader("⚖️ Compare two documents")
    st.caption("Ask one question and see how two documents answer it, side by side.")
    if len(all_sources) < 2:
        st.info("Add at least two documents (sample set or your uploads) to use this view.")
        return
    col_a, col_b = st.columns(2)
    doc_a = col_a.selectbox("Document A", all_sources, index=0, key="cmp_a")
    doc_b = col_b.selectbox("Document B", all_sources, index=1, key="cmp_b")
    question = st.text_input("What do you want to compare?", placeholder="e.g. first-line treatment and monitoring")
    if st.button("Compare", type="primary") and question.strip():
        if doc_a == doc_b:
            st.warning("Choose two different documents.")
        elif detect_pii(question):
            st.warning("Please remove personal identifiers from your question.")
        elif not api_key:
            st.warning("Enter your Groq API key in the sidebar (or add it to Streamlit secrets).")
        elif st.session_state["asked_total"] >= MAX_QUESTIONS:
            st.warning("Session question limit reached. Reload the page to start a new session.")
        else:
            st.session_state["asked_total"] += 1
            try:
                with st.spinner("Comparing documents…"):
                    result = compare_documents(
                        retriever, api_key, FAST_MODEL, model, question, doc_a, doc_b
                    )
                st.session_state["compare"] = {**result, "doc_a": doc_a, "doc_b": doc_b, "question": question}
            except Exception as exc:
                st.error(f"The language model request failed: `{exc}`")

    res = st.session_state.get("compare")
    if not res:
        return
    st.markdown(f"#### {html.escape(res['question'])}")
    if res["query"]:
        st.caption(f"🔎 Searched for: {res['query']}")
    if res["summary"]:
        st.info(res["summary"])
    if res["agreements"]:
        st.markdown("**Where they agree**")
        for item in res["agreements"]:
            st.markdown(f"- {item}")
    if res["differences"]:
        st.markdown("**Where they differ**")
        for d in res["differences"]:
            st.markdown(f"**{d['topic']}**")
            left, right = st.columns(2)
            left.markdown(f"<small>{html.escape(res['doc_a'])}</small>\n\n{d['a']}", unsafe_allow_html=True)
            right.markdown(f"<small>{html.escape(res['doc_b'])}</small>\n\n{d['b']}", unsafe_allow_html=True)
    if res["gaps"]:
        st.caption(f"⚠️ {res['gaps']}")
    for label, name, hits in (("A", res["doc_a"], res["hits_a"]), ("B", res["doc_b"], res["hits_b"])):
        if hits:
            with st.expander(f"📚 Passages from {name}"):
                st.markdown(
                    sources_html({"hits": hit_dicts(hits), "used_sources": [], "terms": query_terms(res["question"])}, label),
                    unsafe_allow_html=True,
                )


if view == "⚖️ Compare":
    compare_view()
    st.stop()

if view == "📊 Evaluation":
    evaluation_view()
    st.stop()

# ---------------------------------------------------------------- history
prompt = st.chat_input("Ask a clinical question…") or st.session_state.pop("pending", None)

if not retriever.chunks:
    st.info("Add documents in the sidebar (PDF, TXT or MD) or enable the sample knowledge base.")

if not st.session_state["messages"] and not prompt:
    st.markdown("**Try a question**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        cols[i % 2].button(q, key=f"ex{i}", on_click=queue_question, args=(q,), width="stretch")

last = len(st.session_state["messages"]) - 1
for i, m in enumerate(st.session_state["messages"]):
    render(m, i, show_followups=(i == last and not prompt))

# ---------------------------------------------------------------- chat
if prompt:
    pii = detect_pii(prompt)
    if pii:
        st.warning(
            f"Your question seems to contain personal identifiers ({', '.join(pii)}). "
            "Please remove them and ask again. ClinicalLens is not designed to handle "
            "patient-identifiable information."
        )
    elif not api_key:
        st.warning("Enter your Groq API key in the sidebar (or add it to Streamlit secrets).")
    elif st.session_state["asked_total"] >= MAX_QUESTIONS:
        st.warning("This session reached its question limit. Reload the page to start a new session.")
    else:
        st.session_state["asked_total"] += 1
        user_msg = {"role": "user", "content": prompt}
        st.session_state["messages"].append(user_msg)
        render(user_msg)

        # Short follow-ups borrow context from the previous user question.
        query = prompt
        prior = [m["content"] for m in st.session_state["messages"][:-1] if m["role"] == "user"]
        if prior and len(prompt.split()) < 6:
            query = f"{prior[-1]} {prompt}"

        with st.spinner("Searching the knowledge base…"):
            ret = retrieve(retriever, api_key, FAST_MODEL, query, top_k, active_sources, smart)

        rewritten = ret.rewritten if ret.rewritten and ret.rewritten != query else ""
        base = {
            "role": "assistant", "terms": query_terms(f"{query} {rewritten}"),
            "follow_ups": [], "limitations": "", "rewritten": rewritten,
        }

        if not ret.hits and not ret.closest:
            reply = {
                **base, "hits": [], "used_sources": [], "confidence": 0.0, "retrieval": 0.0, "llm": 0.0,
                "content": "I couldn't find relevant passages in the selected documents for this question.",
            }
        elif not ret.hits:
            reply = {
                **base, "hits": hit_dicts(ret.closest), "used_sources": [], "confidence": 0.0,
                "retrieval": 0.0, "llm": 0.0,
                "content": "The selected documents don't appear to contain evidence that answers this "
                "question. The closest passages are shown below, but they were judged not relevant.",
            }
        elif ret.confidence < MIN_EVIDENCE:
            reply = {
                **base, "hits": hit_dicts(ret.hits), "used_sources": [],
                "confidence": round(ret.confidence, 3), "retrieval": ret.confidence, "llm": 0.0,
                "content": "The loaded documents don't contain strong enough evidence to answer this "
                "reliably. The closest passages are shown below. Try rephrasing, or upload a source "
                "that covers this topic.",
            }
        else:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["messages"][:-1]
            ]
            try:
                with st.spinner("Synthesizing answer…"):
                    result = ask_llm(api_key, model, prompt, ret.hits, history, style, language)
                reply = {
                    **base, "hits": hit_dicts(ret.hits),
                    "content": result["answer"] or "No answer was generated.",
                    "used_sources": result["used_sources"],
                    "confidence": combine_confidence(ret.confidence, result["llm_confidence"]),
                    "retrieval": ret.confidence, "llm": result["llm_confidence"],
                    "limitations": result["limitations"], "follow_ups": result["follow_ups"],
                }
            except Exception as exc:  # network / auth / rate limit
                reply = {
                    "role": "assistant", "hits": None,
                    "content": f"⚠️ The language model request failed: `{exc}`",
                }

        st.session_state["messages"].append(reply)
        st.session_state["answered"] += 1
        if save_chats:
            save_chat(profile, st.session_state["chat_id"], st.session_state["messages"])
        render(reply, len(st.session_state["messages"]) - 1, show_followups=True)

st.markdown(
    '<div class="disclaimer"><b>Clinical decision support only.</b> Answers are generated from the '
    "loaded documents and may be incomplete or wrong. Always verify against the original source "
    "and apply professional judgment. Not a substitute for clinical care.</div>",
    unsafe_allow_html=True,
)

if st.session_state["messages"]:
    with export_box:
        st.download_button(
            "⬇️ Export conversation (.md)",
            data=conversation_to_markdown(st.session_state["messages"]),
            file_name="clinicallens-conversation.md",
            mime="text/markdown",
            width="stretch",
        )
        st.download_button(
            "⬇️ Export report (.pdf)",
            data=conversation_to_pdf(st.session_state["messages"]),
            file_name="clinicallens-report.pdf",
            mime="application/pdf",
            width="stretch",
        )
