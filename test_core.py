from src import config
from src.ingest import build_chunks, load_directory, split_text
from src.llm import combine_confidence, confidence_label
from src.retriever import Retriever, retrieval_confidence


def _retriever():
    chunks = build_chunks(load_directory(config.KB_DIR), config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    return Retriever(chunks)


def test_split_text_respects_size():
    text = "\n\n".join(["Sentence one. Sentence two." * 20] * 5)
    assert all(len(c) < 1400 for c in split_text(text, 900, 150))


def test_retrieves_right_document():
    hits = _retriever().search("when should metformin be avoided", k=3)
    assert hits and hits[0].chunk.source == "type2-diabetes.md"


def test_no_hits_for_unrelated_query():
    assert _retriever().search("quantum chromodynamics lattice", k=3) == []


def test_confidence_helpers():
    assert retrieval_confidence([]) == 0.0
    assert combine_confidence(1.0, 1.0) == 1.0
    assert confidence_label(0.8)[0] == "High"
    assert confidence_label(0.3)[0] == "Low"


def test_memory_roundtrip(tmp_path, monkeypatch):
    from src import memory

    monkeypatch.setattr(memory, "BASE", tmp_path)
    msgs = [
        {"role": "user", "content": "What is first-line therapy?"},
        {"role": "assistant", "content": "Answer [1]", "hits": [], "confidence": 0.8},
    ]
    memory.save_chat("dr-x", "c1", msgs)
    assert memory.load_chat("dr-x", "c1") == msgs
    assert memory.list_chats("dr-x")[0]["title"].startswith("What is first-line")
    assert memory.list_chats("someone-else") == []
    memory.delete_chat("dr-x", "c1")
    assert memory.list_chats("dr-x") == []

    memory.save_library_file("dr-x", "../evil name.md", b"# hi")
    assert memory.list_library("dr-x") == ["evil-name.md"]
    memory.delete_library_file("dr-x", "evil-name.md")
    assert memory.list_library("dr-x") == []
