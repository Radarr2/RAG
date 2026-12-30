import ingest


def test_strip_think():
    assert ingest.strip_think("<think>x</think>Text") == "Text"


def test_chunk_text_empty_input():
    assert ingest.chunk_text("") == []
    assert ingest.chunk_text("   \n\n  ") == []


def test_chunk_text_short_text_single_chunk_with_metadata():
    chunks = ingest.chunk_text("Kurzer Absatz.", source="notiz.md")
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Kurzer Absatz."
    assert chunks[0]["metadata"] == {"source": "notiz.md", "chunk_index": 0}


def test_chunk_text_respects_size_and_indexes():
    text = "\n\n".join(f"Absatz {i} " + "Wort " * 60 for i in range(10))
    chunks = ingest.chunk_text(text, source="lang.md")
    assert len(chunks) > 1
    assert [c["metadata"]["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(len(c["text"]) <= ingest.CHUNK_SIZE for c in chunks)


def test_chunk_text_context_header_prefixes_every_chunk():
    text = "\n\n".join("Satz. " * 80 for _ in range(6))
    chunks = ingest.chunk_text(text, context_header="[Quelle: a.pdf | Seite 1]")
    assert chunks
    assert all(c["text"].startswith("[Quelle: a.pdf | Seite 1]\n") for c in chunks)


def test_chunk_text_keeps_code_fence_together():
    code = "```python\n" + "x = 1\n" * 20 + "```"
    chunks = ingest.chunk_text(f"Einleitung.\n\n{code}\n\nSchluss.")
    assert any(code in c["text"] for c in chunks)
