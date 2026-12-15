"""Central configuration for ClinicalLens."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "knowledge_base"

APP_NAME = "ClinicalLens"

# Groq model ids change over time -- check https://console.groq.com/docs/models
MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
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
