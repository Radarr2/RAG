"""Stub heavy runtime deps so pure-logic tests run without Ollama/ChromaDB/etc."""
import sys
from unittest.mock import MagicMock

for name in ("chromadb", "ollama", "pymupdf", "numpy", "rank_bm25",
             "PIL", "pptx", "pptx.enum", "pptx.enum.shapes"):
    sys.modules.setdefault(name, MagicMock())
