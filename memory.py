"""Persistent memory: saved conversations and remembered documents.

Everything is stored as plain files under ``data/`` and namespaced by a
profile name, so several people can share one deployment without mixing
chats. NOTE: a profile name is a folder name, not authentication.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from .config import ROOT

BASE = ROOT / "data"
SUPPORTED = {".pdf", ".txt", ".md"}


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
    if ext not in SUPPORTED:
        return
    target = library_dir(profile) / f"{safe_name(Path(name).stem, 'document')}{ext}"
    if not target.exists() or target.stat().st_size != len(data):
        target.write_bytes(data)


def list_library(profile: str) -> list[str]:
    return sorted(p.name for p in library_dir(profile).iterdir() if p.suffix.lower() in SUPPORTED)


def delete_library_file(profile: str, name: str) -> None:
    (library_dir(profile) / Path(name).name).unlink(missing_ok=True)
