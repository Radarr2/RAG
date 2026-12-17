import gzip
import hashlib
import heapq
import json
import math
import re
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chromadb
import numpy as np
import ollama
from rank_bm25 import BM25Okapi

import config
from config import (
    BASE_DIR,
    CACHE_DIR,
    CANDIDATE_K,
    CHAT_MODEL,
    COLLECTION_NAME,
    DB_DIR,
    DOCS_DIR,
    EMBED_MODEL,
    EMBED_QUERY_PREFIX,
    ENABLE_GERMAN_NGRAMS,
    MAX_COSINE_DISTANCE,
    MAX_HISTORY_TURNS,
    RRF_K,
    TOP_K,
)

CHAT_NUM_CTX = getattr(config, "CHAT_NUM_CTX", 8192)
CHAT_TEMPERATURE = getattr(config, "CHAT_TEMPERATURE", 0.2)
OLLAMA_KEEP_ALIVE = getattr(config, "OLLAMA_KEEP_ALIVE", "10m")
RRF_VEC_WEIGHT = getattr(config, "RRF_VEC_WEIGHT", 1.0)
RRF_BM25_WEIGHT = getattr(config, "RRF_BM25_WEIGHT", 1.0)

STOPWORDS = frozenset({
    # German function words
    "aber", "alle", "als", "am", "an", "auch", "auf", "aus", "bei", "bin", "bis",
    "da", "damit", "dann", "das", "dass", "dem", "den", "der", "des", "die", "dies",
    "diese", "diesem", "diesen", "dieser", "dieses", "doch", "durch", "ein", "eine",
    "einem", "einen", "einer", "eines", "er", "es", "etwas", "für", "gibt", "haben",
    "hat", "hier", "ich", "ihr", "ihre", "im", "in", "ist", "kann", "können", "man",
    "mehr", "mit", "nach", "noch", "nur", "oder", "sehr", "sein", "seine", "sich",
    "sie", "sind", "so", "über", "um", "und", "uns", "unter", "vom", "von", "vor",
    "wann", "war", "warum", "was", "welche", "welchem", "welchen", "welcher",
    "welches", "wenn", "wer", "wie", "wir", "wird", "wo", "zu", "zum", "zur",
    # English function words (preserving logic operators like and/or/not)
    "a", "an", "are", "as", "at", "be", "by", "do", "does", "for", "from", "has",
    "have", "how", "i", "in", "is", "it", "of", "on", "that", "the", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "with", "you",
})

BM25_CACHE_VERSION = 3
_BM25_MIN_REL_SCORE = 0.15
_REWRITE_HISTORY_CHAR_LIMIT = 400
_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>\s*")
_HEADER_RE = re.compile(
    r"^\[Quelle:\s*(?P<src>[^|\]]+)"
    r"(?:\s*\|\s*(?:Seite|Folie)\s+\d+)?"
    r"(?:\s*\|\s*(?P<title>[^\]]+))?\]\s*"
)
_MARKER_RE = re.compile(r"\[(?:Bildinhalt|Speaker Notes)\]\s*")
_TOKEN_RE = re.compile(r"[a-zA-ZäöüßÄÖÜ0-9_]+")
_CAMEL_RE = re.compile(
    r"(?<=[a-zäöüß])(?=[A-ZÄÖÜ])|(?<=[A-ZÄÖÜ])(?=[A-ZÄÖÜ][a-zäöüß])"
)

SYSTEM_PROMPT = (
    "Answer the user's question using ONLY the provided context snippets (and any "
    "attached image). Reply in the same language as the user's question while "
    "keeping exact technical terms from the sources. Cite every claim from the "
    "documents inline using the exact bracketed tag of its source snippet "
    "(e.g., [notes.md | chunk 2], [manual.pdf | p. 4 | chunk 1], or "
    "[deck.pptx | slide 3 | chunk 0]). "
    "If the context does not contain the answer, state that explicitly."
)

REWRITE_PROMPT = (
    "Rewrite the follow-up question into a self-contained search query using the "
    "chat history. Keep the exact language and technical terms of the question—do "
    "not translate German terms into English. If the question is already "
    "self-contained, return it unchanged. Output ONLY the rewritten query."
)

IMAGE_QUERY_PROMPT = (
    "Extract the key technical terms, headings, handwritten words, or formulas "
    "visible in this image and combine them with the user's question into one "
    "concise search query in the original language. Output ONLY the search query."
)

_THREAD_LOCAL = threading.local()
_RETRIEVE_POOL = ThreadPoolExecutor(max_workers=2)


def get_ollama_client() -> ollama.Client:
    client = getattr(_THREAD_LOCAL, "ollama_client", None)
    if client is None:
        client = ollama.Client()
        _THREAD_LOCAL.ollama_client = client
    return client


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _normalize_for_bm25(text: str) -> str:
    m = _HEADER_RE.match(text)
    if m:
        stem = Path(m.group("src").strip()).stem
        title = (m.group("title") or "").strip()
        text = f"{stem} {title} {text[m.end():]}"
    return _MARKER_RE.sub(" ", text)


def _expand_word_ngrams(word: str, is_query: bool) -> list[str]:
    total = len(word) - 4
    if total <= 0:
        return []
    if not is_query:
        return list(dict.fromkeys(f"~{word[i : i + 5]}" for i in range(total)))

    limit = 2 if len(word) < 12 else (3 if len(word) < 18 else 4)
    if total <= limit:
        indices = range(total)
    else:
        indices = (round(j * (total - 1) / (limit - 1)) for j in range(limit))
    return list(dict.fromkeys(f"~{word[i : i + 5]}" for i in indices))


def tokenize(text: str, *, is_query: bool = False) -> list[str]:
    cleaned = text if is_query else _normalize_for_bm25(text)
    tokens: list[str] = []

    for raw in _TOKEN_RE.findall(cleaned):
        lower = raw.lower()
        if lower in STOPWORDS:
            continue

        # Split snake_case & camelCase identifiers while preserving the full token
        parts = [p for seg in raw.split("_") if seg for p in _CAMEL_RE.split(seg)]
        if len(parts) > 1:
            tokens.append(lower)
            sub_words = [p.lower() for p in parts if p.lower() not in STOPWORDS]
        else:
            sub_words = [lower]

        for w in sub_words:
            tokens.append(w)
            if ENABLE_GERMAN_NGRAMS and len(w) >= 6 and w.isalpha():
                tokens.extend(_expand_word_ngrams(w, is_query=is_query))

    return tokens


def _bm25_fingerprint(all_ids: list[str], all_docs: list[str]) -> str:
    if len(all_ids) != len(all_docs):
        raise ValueError("BM25 document IDs and texts must have matching lengths.")

    digest = hashlib.sha256()
    digest.update(f"{BM25_CACHE_VERSION}:{ENABLE_GERMAN_NGRAMS}".encode("ascii"))
    for doc_id, document in zip(all_ids, all_docs):
        for value in (doc_id, document):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _restore_bm25(cached: object, fingerprint: str, doc_count: int) -> BM25Okapi | None:
    if not isinstance(cached, dict):
        return None
    if (
        cached.get("version") != BM25_CACHE_VERSION
        or cached.get("fingerprint") != fingerprint
        or cached.get("corpus_size") != doc_count
    ):
        return None

    doc_freqs = cached.get("doc_freqs")
    doc_len = cached.get("doc_len")
    idf = cached.get("idf")
    numeric_fields = ("avgdl", "average_idf", "k1", "b", "epsilon")
    if (
        not isinstance(doc_freqs, list)
        or len(doc_freqs) != doc_count
        or not isinstance(doc_len, list)
        or len(doc_len) != doc_count
        or not isinstance(idf, dict)
        or not all(
            isinstance(cached.get(field), (int, float))
            and math.isfinite(cached[field])
            for field in numeric_fields
        )
    ):
        return None

    bm25 = BM25Okapi.__new__(BM25Okapi)
    bm25.corpus_size = doc_count
    bm25.avgdl = cached["avgdl"]
    bm25.doc_freqs = doc_freqs
    bm25.idf = idf
    bm25.doc_len = doc_len
    bm25.tokenizer = None
    bm25.k1 = cached["k1"]
    bm25.b = cached["b"]
    bm25.epsilon = cached["epsilon"]
    bm25.average_idf = cached["average_idf"]
    return bm25


def build_bm25(all_ids: list[str], all_docs: list[str]) -> BM25Okapi:
    fingerprint = _bm25_fingerprint(all_ids, all_docs)
    cache_path = CACHE_DIR / "bm25_index.json.gz"

    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        print(f"BM25 token cache unavailable; building in memory: {err}")
        return BM25Okapi([tokenize(doc) for doc in all_docs])

    if cache_path.is_file():
        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as cache_file:
                cached = json.load(cache_file)
        except (OSError, EOFError, json.JSONDecodeError, UnicodeDecodeError, zlib.error) as err:
            print(f"BM25 token cache unreadable; rebuilding it: {err}")
        else:
            restored = _restore_bm25(cached, fingerprint, len(all_docs))
            if restored is not None:
                return restored

    bm25 = BM25Okapi([tokenize(doc) for doc in all_docs])
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=CACHE_DIR, suffix=".tmp", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
        with gzip.open(temp_path, "wt", encoding="utf-8", compresslevel=1) as cache_file:
            json.dump(
                {
                    "version": BM25_CACHE_VERSION,
                    "fingerprint": fingerprint,
                    "corpus_size": bm25.corpus_size,
                    "avgdl": bm25.avgdl,
                    "doc_freqs": bm25.doc_freqs,
                    "idf": bm25.idf,
                    "doc_len": bm25.doc_len,
                    "k1": bm25.k1,
                    "b": bm25.b,
                    "epsilon": bm25.epsilon,
                    "average_idf": bm25.average_idf,
                },
                cache_file,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        temp_path.replace(cache_path)
    except OSError as err:
        print(f"Unable to persist BM25 index cache: {err}")
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError as err:
                print(f"Unable to remove temporary BM25 cache: {err}")

    return bm25


def format_citation(meta: dict) -> str:
    if "page" in meta:
        return f"[{meta['source']} | p. {meta['page']} | chunk {meta['chunk_index']}]"
    if "slide" in meta:
        return f"[{meta['source']} | slide {meta['slide']} | chunk {meta['chunk_index']}]"
    return f"[{meta['source']} | chunk {meta['chunk_index']}]"


def parse_image_prefix(raw_input: str) -> tuple[list[str], str]:
    if not raw_input.startswith("@"):
        return [], raw_input

    if raw_input.startswith('@"'):
        end_quote = raw_input.find('"', 2)
        if end_quote != -1:
            candidate = raw_input[2:end_quote]
            rest = raw_input[end_quote + 1 :].strip()
        else:
            candidate, rest = raw_input[2:], ""
    else:
        parts = raw_input.split(" ", 1)
        candidate = parts[0][1:]
        rest = parts[1].strip() if len(parts) > 1 else ""

    for base in (Path.cwd(), BASE_DIR, DOCS_DIR):
        resolved = (
            Path(candidate)
            if Path(candidate).is_absolute()
            else (base / candidate).resolve()
        )
        if resolved.is_file():
            question = rest or "Transkribiere und erkläre dieses Bild anhand des Kontexts."
            return [str(resolved)], question

    raise FileNotFoundError(f"Image not found: {candidate}")


def rewrite_query(question: str, history: list[dict]) -> str:
    if not history:
        return question

    recent = history[-(MAX_HISTORY_TURNS * 2) :]
    lines = []
    for m in recent:
        content = m["content"]
        if m["role"] == "assistant" and len(content) > _REWRITE_HISTORY_CHAR_LIMIT:
            content = content[:_REWRITE_HISTORY_CHAR_LIMIT].rstrip() + "..."
        lines.append(f"{m['role'].capitalize()}: {content}")
    transcript = "\n".join(lines)

    res = get_ollama_client().chat(
        model=CHAT_MODEL,
        think=False,
        keep_alive=OLLAMA_KEEP_ALIVE,
        options={"temperature": 0, "num_ctx": CHAT_NUM_CTX, "num_predict": 96},
        messages=[
            {"role": "system", "content": REWRITE_PROMPT},
            {
                "role": "user",
                "content": f"Chat history:\n{transcript}\n\nFollow-up question: {question}",
            },
        ],
    )
    rewritten = strip_think(res["message"]["content"]).strip(' "\'\n')
    return rewritten or question


def extract_image_search_query(image_inputs: list[str | bytes], question: str) -> str:
    res = get_ollama_client().chat(
        model=CHAT_MODEL,
        think=False,
        keep_alive=OLLAMA_KEEP_ALIVE,
        options={"temperature": 0, "num_ctx": CHAT_NUM_CTX, "num_predict": 96},
        messages=[
            {"role": "system", "content": IMAGE_QUERY_PROMPT},
            {
                "role": "user",
                "content": f"User question: {question}",
                "images": image_inputs,
            },
        ],
    )
    extracted = strip_think(res["message"]["content"]).strip(' "\'\n')
    return extracted or question


def _top_bm25_hits(
    bm25: BM25Okapi, search_query: str, all_ids: list[str], pool_size: int
) -> list[tuple[str, float]]:
    query_tokens = tokenize(search_query, is_query=True)
    if not query_tokens or pool_size <= 0:
        return []

    scores = bm25.get_scores(query_tokens)
    if isinstance(scores, np.ndarray):
        if scores.size == 0:
            return []
        k = min(pool_size, scores.size)
        if k < scores.size:
            top_idx = np.argpartition(scores, -k)[-k:]
        else:
            top_idx = np.arange(scores.size)
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        hits = [(all_ids[int(i)], float(scores[i])) for i in top_idx if scores[i] > 0]
    else:
        top_pairs = heapq.nlargest(
            pool_size,
            ((float(s), i) for i, s in enumerate(scores) if s > 0),
        )
        hits = [(all_ids[i], s) for s, i in top_pairs]

    if not hits:
        return []

    min_score = hits[0][1] * _BM25_MIN_REL_SCORE
    return [(doc_id, score) for doc_id, score in hits if score >= min_score]


def hybrid_retrieve(
    search_query: str,
    collection: chromadb.Collection,
    bm25: BM25Okapi,
    all_ids: list[str],
    doc_lookup: dict[str, tuple[str, dict]],
) -> list[dict]:
    if not all_ids or not search_query.strip():
        return []

    pool_size = min(CANDIDATE_K, len(all_ids))
    bm25_future = _RETRIEVE_POOL.submit(
        _top_bm25_hits, bm25, search_query, all_ids, pool_size
    )

    q_embedding = get_ollama_client().embed(
        model=EMBED_MODEL,
        input=f"{EMBED_QUERY_PREFIX}{search_query}",
        keep_alive=OLLAMA_KEEP_ALIVE,
    )["embeddings"][0]
    vec_res = collection.query(
        query_embeddings=[q_embedding],
        n_results=pool_size,
        include=["distances"],
    )
    vec_ids = vec_res["ids"][0]
    vec_dists = vec_res["distances"][0]
    bm25_hits = bm25_future.result()

    candidates: dict[str, dict] = {}

    def get_entry(doc_id: str) -> dict:
        entry = candidates.get(doc_id)
        if entry is None:
            text, meta = doc_lookup[doc_id]
            entry = {
                "id": doc_id,
                "text": text,
                "metadata": meta,
                "rrf_score": 0.0,
                "vec_rank": None,
                "vec_dist": None,
                "bm25_rank": None,
                "bm25_score": None,
            }
            candidates[doc_id] = entry
        return entry

    vec_rank = 0
    for doc_id, dist in zip(vec_ids, vec_dists):
        if MAX_COSINE_DISTANCE is not None and dist > MAX_COSINE_DISTANCE:
            continue
        vec_rank += 1
        entry = get_entry(doc_id)
        entry["rrf_score"] += RRF_VEC_WEIGHT / (RRF_K + vec_rank)
        entry["vec_rank"] = vec_rank
        entry["vec_dist"] = float(dist)

    for rank, (doc_id, score) in enumerate(bm25_hits, start=1):
        entry = get_entry(doc_id)
        entry["rrf_score"] += RRF_BM25_WEIGHT / (RRF_K + rank)
        entry["bm25_rank"] = rank
        entry["bm25_score"] = score

    fused = sorted(
        candidates.values(),
        key=lambda item: (
            item["rrf_score"],
            -(item["vec_dist"] if item["vec_dist"] is not None else 1.0),
            item["bm25_score"] or 0.0,
        ),
        reverse=True,
    )
    return fused[:TOP_K]


def iter_clean_ollama_stream(messages: list[dict]):
    buf = ""
    in_think = False
    emitted_any = False

    client = get_ollama_client()
    for part in client.chat(
        model=CHAT_MODEL,
        think=False,
        keep_alive=OLLAMA_KEEP_ALIVE,
        options={"temperature": CHAT_TEMPERATURE, "num_ctx": CHAT_NUM_CTX},
        messages=messages,
        stream=True,
    ):
        token = part["message"].get("content", "")
        if not token:
            continue

        buf += token
        while buf:
            if in_think:
                end_idx = buf.find(_CLOSE_THINK)
                if end_idx != -1:
                    buf = buf[end_idx + len(_CLOSE_THINK) :].lstrip()
                    in_think = False
                    continue
                if len(buf) >= len(_CLOSE_THINK):
                    buf = buf[-(len(_CLOSE_THINK) - 1) :]
                break

            start_idx = buf.find(_OPEN_THINK)
            if start_idx != -1:
                before = buf[:start_idx]
                if not emitted_any:
                    before = before.lstrip()
                if before:
                    yield before
                    emitted_any = True
                buf = buf[start_idx + len(_OPEN_THINK) :]
                in_think = True
                continue

            lt_idx = buf.rfind("<")
            if lt_idx != -1 and _OPEN_THINK.startswith(buf[lt_idx:]):
                emit = buf[:lt_idx]
                buf = buf[lt_idx:]
            else:
                emit = buf
                buf = ""

            if not emitted_any:
                emit = emit.lstrip()
            if emit:
                yield emit
                emitted_any = True
            break

    if buf and not in_think:
        if not emitted_any:
            buf = buf.lstrip()
        if buf:
            yield buf


def stream_answer(messages: list[dict]) -> str:
    emitted: list[str] = []
    for chunk in iter_clean_ollama_stream(messages):
        print(chunk, end="", flush=True)
        emitted.append(chunk)
    print("\n")
    return "".join(emitted).strip()


def ask_loop() -> None:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except (chromadb.errors.NotFoundError, ValueError):
        print(
            f"Collection '{COLLECTION_NAME}' does not exist yet. "
            "Put files in 'docs/' and run 'python ingest.py' first."
        )
        return

    stored = collection.get(include=["documents", "metadatas"])
    all_ids = stored["ids"]
    all_docs = stored["documents"]
    all_metas = stored["metadatas"]

    if not all_ids:
        print("Collection is empty. Run 'python ingest.py' first.")
        return

    doc_lookup = dict(zip(all_ids, zip(all_docs, all_metas)))
    bm25 = build_bm25(all_ids, all_docs)

    history: list[dict] = []
    print(
        f"Hybrid Multimodal RAG ready ({len(all_ids)} chunks). "
        "Prefix '@image.jpg ' to attach an image, 'clear' to reset, or 'exit' to quit.\n"
    )

    while True:
        raw_input = input("Question: ").strip()
        if not raw_input:
            continue
        if raw_input.lower() in {"exit", "quit"}:
            break
        if raw_input.lower() == "clear":
            history.clear()
            print("Conversation history cleared.\n")
            continue

        try:
            image_paths, question = parse_image_prefix(raw_input)
        except FileNotFoundError as err:
            print(f"{err}\n")
            continue

        if image_paths:
            search_query = extract_image_search_query(image_paths, question)
            print(f"[Image search query]: {search_query}")
        else:
            search_query = rewrite_query(question, history)
            if search_query != question:
                print(f"[Search query]: {search_query}")

        hits = hybrid_retrieve(
            search_query=search_query,
            collection=collection,
            bm25=bm25,
            all_ids=all_ids,
            doc_lookup=doc_lookup,
        )

        if not hits and not image_paths:
            print(
                f"\nKeine ausreichend relevanten Textstellen gefunden "
                f"(Cosine-Limit: {MAX_COSINE_DISTANCE}).\n"
            )
            continue

        context_blocks = []
        print("\n--- Retrieved Chunks (Hybrid RRF) ---")
        if not hits:
            print("(Keine passenden Dokument-Chunks gefunden – antworte nur anhand des Bildes)")
        for hit in hits:
            tag = format_citation(hit["metadata"])
            vec_info = (
                f"vec #{hit['vec_rank']} (dist: {hit['vec_dist']:.4f})"
                if hit["vec_rank"] is not None
                else "vec: -"
            )
            bm25_info = (
                f"bm25 #{hit['bm25_rank']} (score: {hit['bm25_score']:.2f})"
                if hit["bm25_rank"] is not None
                else "bm25: -"
            )
            print(f"{tag} | RRF: {hit['rrf_score']:.4f} | {vec_info} | {bm25_info}")
            context_blocks.append(f"{tag}\n{hit['text']}")

        context_str = (
            "\n\n---\n\n".join(context_blocks)
            if context_blocks
            else "(Kein passender Dokumentkontext)"
        )
        user_turn = f"Context:\n{context_str}\n\nQuestion: {question}"

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history[-(MAX_HISTORY_TURNS * 2) :])

        user_msg: dict = {"role": "user", "content": user_turn}
        if image_paths:
            user_msg["images"] = image_paths
        messages.append(user_msg)

        print("\n--- Answer ---")
        answer = stream_answer(messages)

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    ask_loop()