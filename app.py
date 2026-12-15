"""ClinicalLens -- medical RAG assistant (Streamlit + Groq). Single-file edition."""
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
    "openai/gpt-oss-120b",
]
DEFAULT_MODEL = MODELS[0]

CHUNK_SIZE = 900      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
DEFAULT_TOP_K = 5

EXAMPLE_QUESTIONS = [
    "What are first-line drug classes for hypertension?",
    "When should metformin be avoided in type 2 diabetes?",
    "How is sepsis managed in the first hour?",
    "How is CURB-65 used to decide where to treat pneumonia?",
]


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

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english", sublinear_tf=True
        )
        self._matrix = (
            self._vectorizer.fit_transform([c.text for c in chunks]) if chunks else None
        )

    def search(self, query: str, k: int = 5, min_score: float = 0.03) -> list[Hit]:
        if self._matrix is None or not query.strip():
            return []
        scores = cosine_similarity(self._vectorizer.transform([query]), self._matrix).ravel()
        order = np.argsort(scores)[::-1][:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]


def retrieval_confidence(hits: list[Hit]) -> float:
    """Heuristic 0-1 score from the strength of the top matches.

    TF-IDF cosine similarity for a good match is usually ~0.2-0.4, so the
    mean of the top 3 scores is scaled by 0.30 and capped at 1.
    """
    if not hits:
        return 0.0
    top = [h.score for h in hits[:3]]
    return float(min(1.0, (sum(top) / len(top)) / 0.30))


# ===== llm =====

import json
import re

from groq import Groq


SYSTEM_PROMPT = """You are a clinical knowledge assistant for healthcare professionals.
Answer ONLY using the numbered context passages provided. Never use outside knowledge.

Rules:
- Cite every factual statement with its passage number, like [1] or [2][3].
- If the context does not contain enough information, say so clearly.
- Be concise, structured, and use precise clinical language.
- Do not give patient-specific orders; present evidence and guideline content.

Respond with a single JSON object with exactly these keys:
{
  "answer": "markdown answer with inline [n] citations",
  "confidence": <integer 0-100: how completely the passages support your answer; stay below 60 if they only partly address the question>,
  "used_sources": [<passage numbers actually cited>],
  "limitations": "one short sentence on gaps or caveats, or an empty string"
}"""


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        page = f", p.{hit.chunk.page}" if hit.chunk.page else ""
        blocks.append(f"[{i}] (Source: {hit.chunk.source}{page})\n{hit.chunk.text}")
    return "\n\n".join(blocks)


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
    return {"answer": raw, "confidence": 40, "used_sources": [], "limitations": ""}


def ask_llm(
    api_key: str,
    model: str,
    question: str,
    hits: list[Hit],
    history: list[dict] | None = None,
) -> dict:
    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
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
        max_tokens=1200,
        response_format={"type": "json_object"},
    )
    data = _parse(response.choices[0].message.content or "")
    try:
        llm_conf = max(0, min(100, int(data.get("confidence", 40)))) / 100
    except (TypeError, ValueError):
        llm_conf = 0.4
    used = [n for n in data.get("used_sources", []) if isinstance(n, int)]
    return {
        "answer": str(data.get("answer", "")).strip(),
        "llm_confidence": llm_conf,
        "used_sources": used,
        "limitations": str(data.get("limitations", "") or "").strip(),
    }


def combine_confidence(retrieval: float, llm: float) -> float:
    """Blend retrieval strength (40%) with the model's self-assessment (60%)."""
    return round(0.4 * retrieval + 0.6 * llm, 3)


def confidence_label(score: float) -> tuple[str, str]:
    if score >= 0.75:
        return "High", "high"
    if score >= 0.5:
        return "Moderate", "mid"
    return "Low", "low"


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
import html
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
.tag {background:#DDF5EE; color:#0A7A5F; font-size:.68rem; padding:2px 8px; border-radius:999px; margin-left:8px;}
.disclaimer {background:#FFF8E6; border:1px solid #F3DFA2; color:#7A5A00; border-radius:12px;
  padding:10px 14px; font-size:.82rem; margin-top:22px;}
section[data-testid="stSidebar"] {border-right: 1px solid #E3ECF2;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- state
st.session_state.setdefault("messages", [])
st.session_state.setdefault("answered", 0)
st.session_state.setdefault("chat_id", new_chat_id())
st.session_state.setdefault("uploader_key", 0)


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

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password", help="Get one at console.groq.com")

    model = st.selectbox("Model", MODELS, index=0)
    top_k = st.slider("Passages to retrieve", 2, 8, DEFAULT_TOP_K)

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

    st.divider()
    st.markdown("#### 💬 Conversations")
    st.button("➕ New chat", use_container_width=True, on_click=new_chat)
    for chat in list_chats(profile)[:12]:
        row = st.columns([5, 1])
        mark = "● " if chat["id"] == st.session_state["chat_id"] else ""
        row[0].button(
            mark + chat["title"], key=f"open_{chat['id']}", on_click=open_chat,
            args=(chat["id"],), use_container_width=True,
        )
        row[1].button("🗑", key=f"del_{chat['id']}", on_click=remove_chat, args=(chat["id"],))

docs: list[tuple[str, bytes]] = sample_docs() if use_sample else []
if remember_docs:
    docs += load_directory(library_dir(profile))
else:
    docs += [(f.name, f.getvalue()) for f in uploads or []]

signature = hashlib.sha1(b"".join(n.encode() + d for n, d in docs)).hexdigest()
retriever = build_index(signature, docs)

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="hero"><h1>🩺 ClinicalLens</h1>'
    "<p>Evidence-based answers from clinical guidelines, research papers and treatment "
    "protocols, with citations and confidence scores.</p>"
    '<span class="pill">📚 Cited sources</span><span class="pill">🎯 Confidence scores</span>'
    '<span class="pill">⚡ Powered by Groq</span></div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
for col, number, label in [
    (c1, len({c.source for c in retriever.chunks}), "Documents"),
    (c2, len(retriever.chunks), "Indexed passages"),
    (c3, st.session_state["answered"], "Questions answered"),
]:
    col.markdown(
        f'<div class="stat"><div class="n">{number}</div><div class="l">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")


# ---------------------------------------------------------------- rendering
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


def sources_html(msg: dict) -> str:
    out = []
    for i, hit in enumerate(msg["hits"], start=1):
        cited = i in msg["used_sources"]
        page = f" · p.{hit['page']}" if hit["page"] else ""
        snippet = html.escape(hit["text"][:380]) + ("…" if len(hit["text"]) > 380 else "")
        tag = '<span class="tag">cited</span>' if cited else ""
        out.append(
            f'<div class="src{" cited" if cited else ""}"><div class="src-head">'
            f'<span>[{i}] {html.escape(hit["source"])}{page}{tag}</span>'
            f'<span class="src-meta">relevance {int(hit["score"] * 100)}%</span></div>'
            f'<div class="src-text">{snippet}</div></div>'
        )
    return "".join(out)


def render(msg: dict) -> None:
    with st.chat_message(msg["role"], avatar="🧑‍⚕️" if msg["role"] == "user" else "🩺"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("hits") is not None:
            if msg.get("limitations"):
                st.caption(f"⚠️ {msg['limitations']}")
            if msg["confidence"] > 0:
                st.markdown(confidence_html(msg), unsafe_allow_html=True)
            if msg["hits"]:
                with st.expander(f"📚 Sources ({len(msg['hits'])})"):
                    st.markdown(sources_html(msg), unsafe_allow_html=True)


# ---------------------------------------------------------------- empty state
if not retriever.chunks:
    st.info("Add documents in the sidebar (PDF, TXT or MD) or enable the sample knowledge base.")

if not st.session_state["messages"]:
    st.markdown("**Try a question**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        cols[i % 2].button(q, key=f"ex{i}", on_click=queue_question, args=(q,), use_container_width=True)

for m in st.session_state["messages"]:
    render(m)

# ---------------------------------------------------------------- chat
prompt = st.chat_input("Ask a clinical question…") or st.session_state.pop("pending", None)

if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state["messages"].append(user_msg)
    render(user_msg)

    if not api_key:
        st.warning("Enter your Groq API key in the sidebar (or add it to Streamlit secrets).")
        st.stop()

    # Short follow-ups borrow context from the previous user question.
    query = prompt
    prior = [m["content"] for m in st.session_state["messages"][:-1] if m["role"] == "user"]
    if prior and len(prompt.split()) < 6:
        query = f"{prior[-1]} {prompt}"

    with st.spinner("Searching the knowledge base…"):
        hits = retriever.search(query, k=top_k)

    if not hits:
        reply = {
            "role": "assistant",
            "content": "I couldn't find relevant passages in the loaded documents for this question.",
            "hits": [], "used_sources": [], "confidence": 0.0,
            "retrieval": 0.0, "llm": 0.0, "limitations": "",
        }
    else:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"][:-1]
        ]
        try:
            with st.spinner("Synthesizing answer…"):
                result = ask_llm(api_key, model, prompt, hits, history)
            retr = retrieval_confidence(hits)
            reply = {
                "role": "assistant",
                "content": result["answer"] or "No answer was generated.",
                "hits": [
                    {"source": h.chunk.source, "page": h.chunk.page, "text": h.chunk.text, "score": h.score}
                    for h in hits
                ],
                "used_sources": result["used_sources"],
                "confidence": combine_confidence(retr, result["llm_confidence"]),
                "retrieval": retr,
                "llm": result["llm_confidence"],
                "limitations": result["limitations"],
            }
        except Exception as exc:  # network / auth / rate limit
            reply = {
                "role": "assistant", "content": f"⚠️ The language model request failed: `{exc}`",
                "hits": None,
            }

    st.session_state["messages"].append(reply)
    st.session_state["answered"] += 1
    if save_chats:
        save_chat(profile, st.session_state["chat_id"], st.session_state["messages"])
    render(reply)

st.markdown(
    '<div class="disclaimer"><b>Clinical decision support only.</b> Answers are generated from the '
    "loaded documents and may be incomplete or wrong. Always verify against the original source "
    "and apply professional judgment. Not a substitute for clinical care.</div>",
    unsafe_allow_html=True,
)
)
