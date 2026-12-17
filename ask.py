import gzip
import hashlib
import json
import math
import re
import tempfile
import zlib
from pathlib import Path

import chromadb
import ollama
from rank_bm25 import BM25Okapi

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

STOPWORDS = {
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
}
BM25_CACHE_VERSION = 2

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


def strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()


def tokenize(text: str) -> list[str]:
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]
    if not ENABLE_GERMAN_NGRAMS:
        return words

    tokens: list[str] = []
    for w in words:
        tokens.append(w)
        if len(w) >= 6 and not w.isdigit():
            tokens.extend(w[i : i + 5] for i in range(len(w) - 4))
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
        or not all(
            isinstance(length, int)
            and length >= 0
            and isinstance(frequencies, dict)
            and all(
                isinstance(term, str)
                and isinstance(count, int)
                and count > 0
                for term, count in frequencies.items()
            )
            and sum(frequencies.values()) == length
            for frequencies, length in zip(doc_freqs, doc_len)
        )
        or not all(
            isinstance(term, str)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            for term, value in idf.items()
        )
    ):
        return None

    vocabulary = {term for frequencies in doc_freqs for term in frequencies}
    if vocabulary != set(idf):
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
        with gzip.open(temp_path, "wt", encoding="utf-8") as cache_file:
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
    transcript = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent
    )
    res = ollama.chat(
        model=CHAT_MODEL,
        think=False,
        options={"temperature": 0},
        messages=[
            {"role": "system", "content": REWRITE_PROMPT},
            {
                "role": "user",
                "content": f"Chat history:\n{transcript}\n\nFollow-up question: {question}",
            },
        ],
    )
    rewritten = strip_think(res["message"]["content"]).strip('"')
    return rewritten or question


def extract_image_search_query(image_paths: list[str], question: str) -> str:
    res = ollama.chat(
        model=CHAT_MODEL,
        think=False,
        options={"temperature": 0},
        messages=[
            {"role": "system", "content": IMAGE_QUERY_PROMPT},
            {
                "role": "user",
                "content": f"User question: {question}",
                "images": image_paths,
            },
        ],
    )
    extracted = strip_think(res["message"]["content"]).strip('"')
    return extracted or question


def hybrid_retrieve(
    search_query: str,
    collection: chromadb.Collection,
    bm25: BM25Okapi,
    all_ids: list[str],
    doc_lookup: dict[str, tuple[str, dict]],
) -> list[dict]:
    pool_size = min(CANDIDATE_K, len(all_ids))

    q_embedding = ollama.embed(
        model=EMBED_MODEL, input=f"{EMBED_QUERY_PREFIX}{search_query}"
    )["embeddings"][0]
    vec_res = collection.query(
        query_embeddings=[q_embedding],
        n_results=pool_size,
        include=["distances"],
    )
    vec_ids = vec_res["ids"][0]
    vec_dists = vec_res["distances"][0]

    query_tokens = tokenize(search_query)
    bm25_scores = bm25.get_scores(query_tokens) if query_tokens else []
    bm25_hits = [
        (all_ids[i], float(bm25_scores[i]))
        for i in sorted(
            range(len(bm25_scores)),
            key=lambda idx: bm25_scores[idx],
            reverse=True,
        )
        if bm25_scores[i] > 0
    ][:pool_size]

    candidates: dict[str, dict] = {}

    def get_entry(doc_id: str) -> dict:
        if doc_id not in candidates:
            text, meta = doc_lookup[doc_id]
            candidates[doc_id] = {
                "id": doc_id,
                "text": text,
                "metadata": meta,
                "rrf_score": 0.0,
                "vec_rank": None,
                "vec_dist": None,
                "bm25_rank": None,
                "bm25_score": None,
            }
        return candidates[doc_id]

    for rank, (doc_id, dist) in enumerate(zip(vec_ids, vec_dists), start=1):
        entry = get_entry(doc_id)
        entry["rrf_score"] += 1.0 / (RRF_K + rank)
        entry["vec_rank"] = rank
        entry["vec_dist"] = dist

    for rank, (doc_id, score) in enumerate(bm25_hits, start=1):
        entry = get_entry(doc_id)
        entry["rrf_score"] += 1.0 / (RRF_K + rank)
        entry["bm25_rank"] = rank
        entry["bm25_score"] = score

    filtered = [
        item
        for item in candidates.values()
        if MAX_COSINE_DISTANCE is None
        or item["bm25_rank"] is not None
        or (item["vec_dist"] is not None and item["vec_dist"] <= MAX_COSINE_DISTANCE)
    ]

    fused = sorted(filtered, key=lambda item: item["rrf_score"], reverse=True)
    return fused[:TOP_K]


def stream_answer(messages: list[dict]) -> str:
    full_chunks: list[str] = []
    buffer = ""
    in_think = False
    started = False

    for part in ollama.chat(
        model=CHAT_MODEL, think=False, messages=messages, stream=True
    ):
        token = part["message"].get("content", "")
        if not token:
            continue
        full_chunks.append(token)

        if not started:
            buffer += token
            if "<think>" in buffer:
                in_think = True
                started = True
            elif len(buffer) >= 7 or not "<think>".startswith(buffer.lstrip()):
                print(buffer, end="", flush=True)
                buffer = ""
                started = True
        elif in_think:
            buffer += token
            if "</think>" in buffer:
                after = buffer.split("</think>", 1)[1].lstrip()
                if after:
                    print(after, end="", flush=True)
                buffer = ""
                in_think = False
        else:
            print(token, end="", flush=True)

    if buffer and not in_think:
        print(buffer, end="", flush=True)
    print("\n")
    return strip_think("".join(full_chunks))


def ask_loop() -> None:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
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

    doc_lookup = {
        doc_id: (doc, meta)
        for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)
    }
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

        context_str = "\n\n---\n\n".join(context_blocks) if context_blocks else "(Kein passender Dokumentkontext)"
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