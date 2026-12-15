# 🩺 ClinicalLens

**Evidence-based answers, with citations and confidence.**

ClinicalLens is a medical **RAG (Retrieval-Augmented Generation)** assistant that retrieves and synthesizes information from clinical guidelines, research papers and treatment protocols. Every answer comes with **inline citations**, **source passages** and a **confidence score**.

Built with **Streamlit** and the **Groq API**.

> ⚠️ **Clinical decision support only.** The bundled documents are short demo summaries, not official guidelines. Upload real, trusted sources for actual use, and always verify against the original document.

## Features

- Modern Streamlit UI: hero header, stat cards, chat interface, colour-coded confidence meter
- Upload PDF, TXT or Markdown documents; they are indexed instantly
- Answers restricted to retrieved context, with `[1]`, `[2]` citations
- Expandable source cards showing file, page, relevance and which passages were cited
- Confidence score = 40% retrieval strength + 60% model self-assessment
- Follow-up questions keep conversational context
- **Persistent memory:** conversations are saved and reopened from the sidebar; uploaded documents are remembered and re-indexed automatically
- Profile names keep each person's chats and documents separate
- Lightweight TF-IDF retriever: no GPU or heavy embedding models, deploys easily on Streamlit Cloud

## How it works

```
Documents (PDF/TXT/MD) → chunking → TF-IDF index
Question → top-k passages → Groq LLM (JSON output) → answer + citations + confidence
```

## Project structure

```
clinical-lens/
├── app.py                      # Streamlit UI
├── src/
│   ├── config.py               # settings, models, example questions
│   ├── ingest.py               # loading + chunking
│   ├── retriever.py            # TF-IDF search + retrieval confidence
│   └── llm.py                  # Groq call, prompt, confidence blending
├── data/knowledge_base/        # sample documents
├── tests/test_core.py
├── .streamlit/config.toml      # theme
└── requirements.txt
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit secrets.toml and add your Groq key (https://console.groq.com)

streamlit run app.py
```

Run tests with `pytest`.

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: ClinicalLens"
git branch -M main
git remote add origin https://github.com/<your-username>/clinical-lens.git
git push -u origin main
```

`.streamlit/secrets.toml` and `.env` are git-ignored, so your API key is never uploaded.

## Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Select your repo, branch `main`, main file `app.py`.
3. Open **Advanced settings → Secrets** and paste:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Deploy.

## Memory

Chats are saved as JSON in `data/memory/<profile>/` and uploaded documents in `data/library/<profile>/` (both git-ignored). Toggle saving in the sidebar.

- **Streamlit Community Cloud** storage is ephemeral: files reset when the app restarts or redeploys. For durable memory there, replace `src/memory.py` with a database (Supabase, SQLite on a volume, etc.) using the same functions.
- A profile name separates workspaces but is **not authentication**, and anyone using a public deployment can see other profiles' names if they guess them. Never enter patient-identifiable information.

## Customising

- **Models:** edit `MODELS` in `src/config.py` (check current ids at console.groq.com/docs/models).
- **Better retrieval:** swap `Retriever` for embeddings (e.g. `sentence-transformers` + FAISS) while keeping the same `search()` interface.
- **Your data:** drop PDFs/MD files into `data/knowledge_base/` or upload them in the sidebar.

## License

MIT
