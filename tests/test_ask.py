import pytest

import ask


def test_strip_think_removes_reasoning_block():
    assert ask.strip_think("<think>secret</think>\nAnswer.") == "Answer."
    assert ask.strip_think("Plain answer.") == "Plain answer."


def test_tokenize_drops_german_and_english_stopwords():
    tokens = ask.tokenize("Der Sensor und die Messung ist wichtig", is_query=True)
    assert "sensor" in tokens and "messung" in tokens
    assert "der" not in tokens and "und" not in tokens and "die" not in tokens


def test_tokenize_splits_camel_and_snake_case():
    tokens = ask.tokenize("hybridRetrieve chunk_size", is_query=True)
    assert "hybridretrieve" in tokens
    assert "hybrid" in tokens and "retrieve" in tokens
    assert "chunk" in tokens and "size" in tokens


def test_tokenize_long_german_word_gets_ngrams():
    tokens = ask.tokenize("Qualitätssicherung", is_query=False)
    assert "qualitätssicherung" in tokens
    assert any(t.startswith("~") for t in tokens)


def test_tokenize_document_header_becomes_searchable():
    tokens = ask.tokenize("[Quelle: skript.pdf | Seite 4 | Sensorik]\nMesswerte")
    assert "skript" in tokens and "sensorik" in tokens and "messwerte" in tokens


def test_format_citation_variants():
    assert ask.format_citation({"source": "a.pdf", "page": 4, "chunk_index": 1}) == "[a.pdf | p. 4 | chunk 1]"
    assert ask.format_citation({"source": "b.pptx", "slide": 3, "chunk_index": 0}) == "[b.pptx | slide 3 | chunk 0]"
    assert ask.format_citation({"source": "c.md", "chunk_index": 2}) == "[c.md | chunk 2]"


def test_parse_image_prefix_without_image():
    assert ask.parse_image_prefix("Was ist ein Sensor?") == ([], "Was ist ein Sensor?")


def test_parse_image_prefix_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        ask.parse_image_prefix("@gibtsnicht.png erklär das")


def test_bm25_fingerprint_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        ask._bm25_fingerprint(["a"], ["x", "y"])
