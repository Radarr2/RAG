# Local Hybrid RAG

A fully local question-answering system for my university lecture materials.
It indexes PDFs, PowerPoint decks and images, then answers questions in German
or English using only the indexed sources — with inline citations to the exact
document, page or slide.

Built as a personal learning project in my first semester of
*Informatik Technischer Systeme* (B.Sc.) at HAW Hamburg. I developed it
iteratively with AI coding tools, testing each step against my real lecture
documents and tuning the system for the hardware I have at home
(RTX 4070 Laptop, 8 GB VRAM). Nothing leaves the machine: embeddings, OCR
and generation all run locally via Ollama.

## How it works

```
docs/ (PDF, PPTX, images, text)
  -> ingest.py   extract text, OCR image-heavy pages/slides with a local
                 vision model, chunk with overlap, embed, store in ChromaDB
  -> ask.py      hybrid retrieval: vector search (bge-m3) + BM25 keyword
                 search, fused with Reciprocal Rank Fusion; German-aware
                 tokenization (compound-word n-grams, stopwords)
  -> app.py      Streamlit chat UI with source snippets and citations
```

- **Embeddings:** `bge-m3` via Ollama (multilingual, runs locally)
- **Chat / OCR model:** `qwen3-vl:8b` via Ollama
- **Vector store:** ChromaDB (persistent, local, cosine similarity)
- **Keyword search:** BM25 (`rank-bm25`) over the same chunks
- **Incremental indexing:** a SHA-256 manifest means unchanged files are
  skipped on re-ingest; OCR results are cached by file hash

## Design decisions I had to make

- **Hybrid instead of vector-only retrieval:** pure embeddings missed exact
  technical terms from the slides; BM25 alone missed paraphrases. Fusing both
  rankings with RRF fixed most of those failures.
- **Chunk size 1100 / overlap 180:** keeps most slides, proofs and code blocks
  in one chunk without drowning the context window.
- **OCR only when needed:** pages with little extractable text or large image
  areas go through the vision model; everything else uses the embedded text.
  OCR is cached and runs with one worker to avoid VRAM spikes on a single GPU.
- **Citations or it didn't happen:** the system prompt forces answers to cite
  the source tag of every claim and to say explicitly when the documents
  don't contain the answer.

## Setup

Requirements: Python 3.11+, [Ollama](https://ollama.com) running locally.

```bash
ollama pull bge-m3
ollama pull qwen3-vl:8b
pip install -r requirements.txt
# put your own documents into docs/
python ingest.py
streamlit run app.py
```

## Limitations / next steps

- Unit tests cover the pure logic (tokenization, chunking, citations) with
  heavy dependencies stubbed, so they run without Ollama or ChromaDB:
  `pip install pytest && python -m pytest tests -q`
- Retrieval quality is tuned on my lecture corpus, not benchmarked formally.
  Planned: a small golden set of questions with known source pages, scored
  with Recall@5 / MRR, so changes are measured instead of guessed.
- Planned: cross-encoder reranking of the fused candidates
  (e.g. Qwen3-Reranker-0.6B) before generation.
- Planned: A/B test `qwen3-embedding:0.6b` against `bge-m3` on the golden set.
- Planned: dedicated OCR model (GLM-OCR) instead of the general vision model,
  to free VRAM during ingest.
- Large scanned documents are slow to ingest on consumer hardware.

## Note on documents

Lecture slides and course PDFs are not part of this repository; `docs/` is
meant for your own files.
