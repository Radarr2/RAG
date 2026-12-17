from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"
CACHE_DIR = BASE_DIR / ".rag_cache"
OCR_CACHE_DIR = CACHE_DIR / "ocr"
MANIFEST_PATH = CACHE_DIR / "index_manifest.json"
COLLECTION_NAME = "rag_docs"

# Chunking & retrieval tuning
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
CANDIDATE_K = 15
RRF_K = 60
MAX_COSINE_DISTANCE = 0.65  # Drop vector-only hits above this distance (None disables)
ENABLE_GERMAN_NGRAMS = True # Add 5-grams in BM25 for German compound nouns
MAX_HISTORY_TURNS = 4

# OCR triggers (cached by SHA-256 so repeated runs stay fast)
OCR_DPI = 200
OCR_WORKERS = 2
PDF_MIN_TEXT_CHARS = 80     # OCR mixed PDF pages with sparse text + large image area
PDF_IMAGE_AREA_RATIO = 0.20
PPTX_OCR_IMAGES = True
PPTX_MIN_IMAGE_PX = 200     # Skip small icons/bullets

# Multilingual Ollama models (bge-m3 uses no task prefixes)
EMBED_MODEL = "bge-m3"
EMBED_DOC_PREFIX = ""
EMBED_QUERY_PREFIX = ""
CHAT_MODEL = "qwen3-vl:8b"