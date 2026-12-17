from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"
CACHE_DIR = BASE_DIR / ".rag_cache"
OCR_CACHE_DIR = CACHE_DIR / "ocr"
MANIFEST_PATH = CACHE_DIR / "index_manifest.json"
COLLECTION_NAME = "rag_docs"

# Chunking & retrieval tuning
CHUNK_SIZE = 1100            # Keeps most slides, proofs & code blocks in one chunk
CHUNK_OVERLAP = 180
TOP_K = 5
CANDIDATE_K = 30             # Deeper fusion pool; negligible latency cost
RRF_K = 30                   # Sharper top-rank weighting than 60 for small pools
MAX_COSINE_DISTANCE = 0.55   # Calibrated for bge-m3's tighter distance distribution
ENABLE_GERMAN_NGRAMS = True  # Best applied only to long words (9+ chars) in ask.py
MAX_HISTORY_TURNS = 4

# OCR triggers (cached by SHA-256)
OCR_DPI = 150                # ~44% fewer vision tokens than 200 (keep 200 for tiny handwriting)
OCR_WORKERS = 1              # Prevents VLM VRAM/KV-cache spikes on a single GPU
PDF_MIN_TEXT_CHARS = 180     # Catches diagram slides that still have titles/captions
PDF_IMAGE_AREA_RATIO = 0.25
PPTX_OCR_IMAGES = True
PPTX_MIN_IMAGE_PX = 180      # Captures formula crops while skipping small icons

# Multilingual Ollama models (bge-m3 uses no task prefixes)
EMBED_MODEL = "bge-m3"
EMBED_DOC_PREFIX = ""
EMBED_QUERY_PREFIX = ""
CHAT_MODEL = "qwen3-vl:8b"

# Optional generation & fusion hooks for ask.py
CHAT_NUM_CTX = 8192          # Prevents silent context truncation or oversized KV cache
CHAT_TEMPERATURE = 0.2       # Lower variance / higher citation faithfulness for RAG
OLLAMA_KEEP_ALIVE = "10m"    # Avoids cold-reloading models between consecutive turns
RRF_VEC_WEIGHT = 1.0
RRF_BM25_WEIGHT = 1.0