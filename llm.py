"""Groq LLM call, structured output and confidence scoring."""
from __future__ import annotations

import json
import re

from groq import Groq

from .retriever import Hit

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
