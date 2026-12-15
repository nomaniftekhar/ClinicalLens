"""ClinicalLens -- medical RAG assistant (Streamlit + Groq)."""
from __future__ import annotations

import hashlib
import html
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `src` importable on any host

from src import config, memory  # noqa: E402
from src.ingest import build_chunks, load_directory
from src.llm import ask_llm, combine_confidence, confidence_label
from src.retriever import Retriever, retrieval_confidence

st.set_page_config(
    page_title=config.APP_NAME, page_icon="🩺", layout="wide", initial_sidebar_state="expanded"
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
st.session_state.setdefault("chat_id", memory.new_chat_id())
st.session_state.setdefault("uploader_key", 0)


def queue_question(text: str) -> None:
    st.session_state["pending"] = text


def new_chat() -> None:
    st.session_state["messages"] = []
    st.session_state["answered"] = 0
    st.session_state["chat_id"] = memory.new_chat_id()


def open_chat(chat_id: str) -> None:
    msgs = memory.load_chat(st.session_state["active_profile"], chat_id)
    st.session_state["messages"] = msgs
    st.session_state["answered"] = sum(m["role"] == "assistant" for m in msgs)
    st.session_state["chat_id"] = chat_id


def remove_chat(chat_id: str) -> None:
    memory.delete_chat(st.session_state["active_profile"], chat_id)
    if chat_id == st.session_state["chat_id"]:
        new_chat()


def remove_document(name: str) -> None:
    memory.delete_library_file(st.session_state["active_profile"], name)


@st.cache_resource(show_spinner="Indexing documents…")
def build_index(signature: str, _docs: list[tuple[str, bytes]]) -> Retriever:
    return Retriever(build_chunks(_docs, config.CHUNK_SIZE, config.CHUNK_OVERLAP))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🩺 ClinicalLens")
    st.caption("Evidence-based answers with citations and confidence scores.")

    api_key = config.get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password", help="Get one at console.groq.com")

    model = st.selectbox("Model", config.MODELS, index=0)
    top_k = st.slider("Passages to retrieve", 2, 8, config.DEFAULT_TOP_K)

    st.divider()
    profile = memory.safe_name(
        st.text_input(
            "Profile name",
            value="default",
            help="Your saved chats and documents are stored under this name. "
            "It separates workspaces; it is not a password.",
        )
    )
    if st.session_state.get("active_profile") != profile:
        st.session_state["active_profile"] = profile
        saved = memory.list_chats(profile)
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
            memory.save_library_file(profile, f.name, f.getvalue())
        st.session_state["uploader_key"] += 1
        st.rerun()

    library = memory.list_library(profile)
    if library:
        with st.expander(f"📁 Saved documents ({len(library)})"):
            for name in library:
                row = st.columns([5, 1])
                row[0].caption(name)
                row[1].button("🗑", key=f"rm_{name}", on_click=remove_document, args=(name,))

    st.divider()
    st.markdown("#### 💬 Conversations")
    st.button("➕ New chat", use_container_width=True, on_click=new_chat)
    for chat in memory.list_chats(profile)[:12]:
        row = st.columns([5, 1])
        mark = "● " if chat["id"] == st.session_state["chat_id"] else ""
        row[0].button(
            mark + chat["title"], key=f"open_{chat['id']}", on_click=open_chat,
            args=(chat["id"],), use_container_width=True,
        )
        row[1].button("🗑", key=f"del_{chat['id']}", on_click=remove_chat, args=(chat["id"],))

docs: list[tuple[str, bytes]] = load_directory(config.KB_DIR) if use_sample else []
if remember_docs:
    docs += load_directory(memory.library_dir(profile))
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
    for i, q in enumerate(config.EXAMPLE_QUESTIONS):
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
        memory.save_chat(profile, st.session_state["chat_id"], st.session_state["messages"])
    render(reply)

st.markdown(
    '<div class="disclaimer"><b>Clinical decision support only.</b> Answers are generated from the '
    "loaded documents and may be incomplete or wrong. Always verify against the original source "
    "and apply professional judgment. Not a substitute for clinical care.</div>",
    unsafe_allow_html=True,
)
