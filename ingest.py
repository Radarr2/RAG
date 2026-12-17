import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chromadb
import pymupdf
import ollama
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from config import (
    CACHE_DIR,
    CHAT_MODEL,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DB_DIR,
    DOCS_DIR,
    EMBED_DOC_PREFIX,
    EMBED_MODEL,
    MANIFEST_PATH,
    OCR_CACHE_DIR,
    OCR_DPI,
    OCR_WORKERS,
    PDF_IMAGE_AREA_RATIO,
    PDF_MIN_TEXT_CHARS,
    PPTX_MIN_IMAGE_PX,
    PPTX_OCR_IMAGES,
)

SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".pptx", ".png", ".jpg", ".jpeg", ".webp"}
RASTER_IMG_EXTS = {"png", "jpg", "jpeg", "webp"}
EMBED_BATCH_SIZE = 32

SEPARATORS = [
    r"\n(?=#{1,6}\s)",   # Markdown headings
    r"\n\s*\n",          # Paragraphs, lists, tables
    r"\n",               # Line breaks
    r"(?<=[.!?])\s+",    # Sentence boundaries
    r"\s+",              # Word boundaries
]

OCR_PROMPT = (
    "Transcribe all printed text, handwritten notes, formulas, and diagram labels "
    "from this image verbatim in their original language (e.g., German). Preserve "
    "headings, bullet points, and tables as Markdown. Do NOT summarize, translate, "
    "or correct spelling. If the image is purely decorative with no meaningful "
    "text or diagram, return an empty string. Mark genuinely illegible words as "
    "[unleserlich]."
)


def strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _file_record(path: Path, previous: str | dict | None) -> dict:
    stat = path.stat()
    cached_digest = (
        previous.get("sha256")
        if isinstance(previous, dict)
        and previous.get("size") == stat.st_size
        and previous.get("mtime_ns") == stat.st_mtime_ns
        else None
    )
    digest = cached_digest if isinstance(cached_digest, str) else sha256_file(path)
    return {"sha256": digest, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _manifest_digest(record: str | dict | None) -> str | None:
    if isinstance(record, str):
        return record
    if isinstance(record, dict) and isinstance(record.get("sha256"), str):
        return record["sha256"]
    return None


def _ocr_cache_key(img_bytes: bytes) -> str:
    key_material = f"{CHAT_MODEL}:".encode("utf-8") + img_bytes
    return hashlib.sha256(key_material).hexdigest()


def ocr_image_bytes(img_bytes: bytes, label: str = "") -> str:
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = OCR_CACHE_DIR / f"{_ocr_cache_key(img_bytes)}.txt"

    if cache_file.is_file():
        return cache_file.read_text(encoding="utf-8")

    if label:
        print(f"  OCR: {label}...")
    res = ollama.chat(
        model=CHAT_MODEL,
        think=False,
        options={"temperature": 0},
        messages=[{"role": "user", "content": OCR_PROMPT, "images": [img_bytes]}],
    )
    text = strip_think(res["message"]["content"])
    cache_file.write_text(text, encoding="utf-8")

    return text


def _ocr_images(images: list[tuple[bytes, str]]) -> list[str]:
    if not images:
        return []
    if OCR_WORKERS < 1:
        raise ValueError("OCR_WORKERS must be at least one.")

    unique_images: dict[str, tuple[bytes, str]] = {}
    image_keys = []
    for img_bytes, label in images:
        key = _ocr_cache_key(img_bytes)
        image_keys.append(key)
        unique_images.setdefault(key, (img_bytes, label))

    requests = list(unique_images.values())
    if OCR_WORKERS == 1 or len(requests) == 1:
        results = [ocr_image_bytes(img_bytes, label) for img_bytes, label in requests]
    else:
        with ThreadPoolExecutor(max_workers=min(OCR_WORKERS, len(requests))) as pool:
            results = list(pool.map(lambda item: ocr_image_bytes(*item), requests))

    result_by_key = dict(zip(unique_images, results))
    return [result_by_key[key] for key in image_keys]


def _recursive_split(text: str, separators: list[str], max_size: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_size:
        return [text]

    for idx, sep in enumerate(separators):
        parts = [p.strip() for p in re.split(sep, text) if p.strip()]
        if len(parts) > 1:
            units = []
            for part in parts:
                if len(part) <= max_size:
                    units.append(part)
                else:
                    units.extend(_recursive_split(part, separators[idx + 1 :], max_size))
            return units

    return [text[i : i + max_size] for i in range(0, len(text), max_size)]


def _extract_atomic_units(text: str, max_size: int) -> list[str]:
    units = []
    for seg in re.split(r"(```[\s\S]*?```)", text):
        stripped = seg.strip()
        if not stripped:
            continue
        if stripped.startswith("```") and stripped.endswith("```") and len(stripped) <= max_size:
            units.append(stripped)
        else:
            units.extend(_recursive_split(stripped, SEPARATORS, max_size))
    return units


def chunk_text(text: str, context_header: str = "", **base_meta) -> list[dict]:
    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE.")

    prefix = f"{context_header}\n" if context_header else ""
    body_limit = max(CHUNK_SIZE - len(prefix), 150)
    overlap_limit = min(CHUNK_OVERLAP, body_limit - 1)

    units = _extract_atomic_units(text, body_limit)
    if not units:
        return []

    chunks = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        sep_len = 2 if current else 0
        if current_len + sep_len + len(unit) <= body_limit:
            current.append(unit)
            current_len += sep_len + len(unit)
            continue

        chunks.append(
            {
                "text": prefix + "\n\n".join(current),
                "metadata": {**base_meta, "chunk_index": len(chunks)},
            }
        )

        overlap_units: list[str] = []
        overlap_len = 0
        for prev in reversed(current):
            added = len(prev) + (2 if overlap_units else 0)
            if overlap_len + added <= overlap_limit:
                overlap_units.insert(0, prev)
                overlap_len += added
            else:
                break

        if not overlap_units and overlap_limit > 0:
            tail = current[-1][-overlap_limit:]
            tail = re.sub(r"^\S*\s+", "", tail).strip()
            if tail:
                overlap_units = [tail]

        while overlap_units and len("\n\n".join(overlap_units + [unit])) > body_limit:
            overlap_units.pop(0)

        current = overlap_units + [unit]
        current_len = len("\n\n".join(current))

    if current:
        chunks.append(
            {
                "text": prefix + "\n\n".join(current),
                "metadata": {**base_meta, "chunk_index": len(chunks)},
            }
        )

    return chunks


def _page_image_ratio(page: pymupdf.Page) -> float:
    page_area = max(page.rect.width, 0.0) * max(page.rect.height, 0.0)
    if page_area <= 0:
        return 0.0
    img_area = 0.0
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if not rect.is_empty:
            img_area += max(rect.width, 0.0) * max(rect.height, 0.0)
    return min(img_area / page_area, 1.0)


def extract_pdf(path: Path, source: str) -> list[dict]:
    page_texts = []
    ocr_text_by_page: dict[int, str] = {}
    pending_images: list[tuple[bytes, str]] = []
    pending_pages: list[int] = []
    batch_limit = max(OCR_WORKERS, 1) * 2

    def flush_ocr_batch() -> None:
        if pending_images:
            results = _ocr_images(pending_images)
            ocr_text_by_page.update(zip(pending_pages, results))
            pending_images.clear()
            pending_pages.clear()

    with pymupdf.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text").strip()
            needs_ocr = not page_text or (
                len(page_text) < PDF_MIN_TEXT_CHARS
                and _page_image_ratio(page) >= PDF_IMAGE_AREA_RATIO
            )
            if needs_ocr:
                pix = page.get_pixmap(dpi=OCR_DPI)
                pending_images.append(
                    (pix.tobytes("png"), f"{source} (p. {page_num})")
                )
                pending_pages.append(page_num)
                if len(pending_images) >= batch_limit:
                    flush_ocr_batch()
            page_texts.append((page_num, page_text))

    flush_ocr_batch()
    chunks = []
    for page_num, page_text in page_texts:
        ocr_text = ocr_text_by_page.get(page_num)
        if ocr_text:
            page_text = ocr_text
        if page_text:
            header = f"[Quelle: {source} | Seite {page_num}]"
            chunks.extend(
                chunk_text(
                    page_text,
                    context_header=header,
                    source=source,
                    page=page_num,
                )
            )
    return chunks


def _iter_shapes(shapes):
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _safe_picture_blob(shape) -> tuple[str, bytes] | None:
    if shape.shape_type != MSO_SHAPE_TYPE.PICTURE:
        return None
    try:
        img = shape.image
        if img.ext.lower() not in RASTER_IMG_EXTS:
            return None
        w, h = img.size
        if w < PPTX_MIN_IMAGE_PX or h < PPTX_MIN_IMAGE_PX:
            return None
        return img.sha1, img.blob
    except Exception:
        return None


def extract_pptx(path: Path, source: str) -> list[dict]:
    prs = Presentation(path)
    repeated_logos: set[str] = set()

    if PPTX_OCR_IMAGES and len(prs.slides) >= 4:
        slide_counts: Counter[str] = Counter()
        for slide in prs.slides:
            seen_on_slide = set()
            for shape in _iter_shapes(slide.shapes):
                pic = _safe_picture_blob(shape)
                if pic:
                    seen_on_slide.add(pic[0])
            slide_counts.update(seen_on_slide)
        repeated_logos = {sha for sha, cnt in slide_counts.items() if cnt >= 3}

    slides_data = []
    ocr_texts: list[str] = []
    pending_images: list[tuple[bytes, str]] = []
    batch_limit = max(OCR_WORKERS, 1) * 2

    def flush_ocr_batch() -> None:
        if pending_images:
            ocr_texts.extend(_ocr_images(pending_images))
            pending_images.clear()

    for slide_num, slide in enumerate(prs.slides, start=1):
        title_shape = slide.shapes.title
        slide_title = (
            re.sub(r"\s+", " ", title_shape.text).strip()
            if title_shape and title_shape.has_text_frame
            else ""
        )

        parts: list[tuple[str, str | int]] = []
        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame:
                lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                if lines:
                    parts.append(("text", "\n".join(lines)))

            if shape.has_table:
                rows = []
                for r_idx, row in enumerate(shape.table.rows):
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    rows.append("| " + " | ".join(cells) + " |")
                    if r_idx == 0:
                        rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
                if rows:
                    parts.append(("text", "\n".join(rows)))

            if PPTX_OCR_IMAGES:
                pic = _safe_picture_blob(shape)
                if pic and pic[0] not in repeated_logos:
                    image_idx = len(ocr_texts) + len(pending_images)
                    parts.append(("image", image_idx))
                    pending_images.append(
                        (pic[1], f"{source} (slide {slide_num} img)")
                    )
                    if len(pending_images) >= batch_limit:
                        flush_ocr_batch()

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(("text", f"[Speaker Notes]\n{notes}"))

        slides_data.append((slide_num, slide_title, parts))

    flush_ocr_batch()
    chunks = []
    for slide_num, slide_title, parts in slides_data:
        slide_parts = []
        for kind, value in parts:
            if kind == "text":
                slide_parts.append(value)
            else:
                ocr_text = ocr_texts[value]
                if ocr_text:
                    slide_parts.append(f"[Bildinhalt]\n{ocr_text}")

        slide_text = "\n\n".join(slide_parts).strip()
        if slide_text:
            header = f"[Quelle: {source} | Folie {slide_num}"
            if slide_title:
                header += f" | {slide_title}"
            header += "]"
            meta = {"source": source, "slide": slide_num}
            if slide_title:
                meta["title"] = slide_title
            chunks.extend(chunk_text(slide_text, context_header=header, **meta))

    return chunks


def extract_file(path: Path, source: str) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        return chunk_text(text, context_header=f"[Quelle: {source}]", source=source)
    if suffix == ".pdf":
        return extract_pdf(path, source)
    if suffix == ".pptx":
        return extract_pptx(path, source)
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        extracted = ocr_image_bytes(path.read_bytes(), label=source)
        if not extracted:
            return []
        return chunk_text(extracted, context_header=f"[Quelle: {source}]", source=source)
    return []


def current_index_config() -> dict:
    return {
        "embed_model": EMBED_MODEL,
        "embed_doc_prefix": EMBED_DOC_PREFIX,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "ocr_dpi": OCR_DPI,
        "pdf_min_text_chars": PDF_MIN_TEXT_CHARS,
        "pdf_image_area_ratio": PDF_IMAGE_AREA_RATIO,
        "pptx_ocr_images": PPTX_OCR_IMAGES,
        "pptx_min_image_px": PPTX_MIN_IMAGE_PX,
    }


def add_chunks(
    collection: chromadb.Collection,
    chunks: list[dict],
    batch_size: int = EMBED_BATCH_SIZE,
) -> None:
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        metas = [c["metadata"] for c in batch]
        ids = []
        for m in metas:
            loc = (
                f"p{m['page']}"
                if "page" in m
                else (f"s{m['slide']}" if "slide" in m else "doc")
            )
            ids.append(f"{m['source']}_{loc}_c{m['chunk_index']}")

        prefixed = [f"{EMBED_DOC_PREFIX}{t}" for t in texts]
        embeddings = ollama.embed(model=EMBED_MODEL, input=prefixed)["embeddings"]
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metas,
        )


def build_index(force_rebuild: bool = False) -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    disk_files = {
        p.relative_to(DOCS_DIR).as_posix(): p
        for p in sorted(DOCS_DIR.rglob("*"))
        if p.is_file()
        and not p.name.startswith("~$")
        and p.suffix.lower() in SUPPORTED_EXTS
    }

    manifest = (
        json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if MANIFEST_PATH.is_file()
        else {"config": {}, "files": {}}
    )
    cfg = current_index_config()
    config_changed = manifest.get("config") != cfg

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = None
    if not force_rebuild and not config_changed:
        try:
            collection = client.get_collection(name=COLLECTION_NAME)
        except chromadb.errors.NotFoundError:
            collection = None

    full_rebuild = force_rebuild or config_changed or collection is None
    if full_rebuild:
        reason = "forced" if force_rebuild else ("config changed" if config_changed else "new index")
        print(f"Rebuilding collection ({reason})...")
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        collection = client.create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )
        old_files: dict[str, str | dict] = {}
    else:
        old_files = manifest.get("files", {})

    new_files = {
        rel: _file_record(path, old_files.get(rel))
        for rel, path in disk_files.items()
    }
    removed = sorted(set(old_files) - set(new_files))
    to_index = sorted(
        rel
        for rel, record in new_files.items()
        if _manifest_digest(old_files.get(rel)) != record["sha256"]
    )

    if not removed and not to_index:
        MANIFEST_PATH.write_text(
            json.dumps({"config": cfg, "files": new_files}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Index up to date ({collection.count()} chunks across {len(disk_files)} files).")
        return

    for rel in removed:
        print(f"Removing deleted file: {rel}")
        collection.delete(where={"source": rel})

    added_chunks = 0
    pending_chunks = []
    for rel in to_index:
        if not full_rebuild and rel in old_files:
            collection.delete(where={"source": rel})
        print(f"Indexing: {rel}")
        chunks = extract_file(disk_files[rel], source=rel)
        if chunks:
            added_chunks += len(chunks)
            pending_chunks.extend(chunks)
            while len(pending_chunks) >= EMBED_BATCH_SIZE:
                add_chunks(collection, pending_chunks[:EMBED_BATCH_SIZE])
                del pending_chunks[:EMBED_BATCH_SIZE]

    if pending_chunks:
        add_chunks(collection, pending_chunks)

    MANIFEST_PATH.write_text(
        json.dumps({"config": cfg, "files": new_files}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Done: updated {len(to_index)} file(s) (+{added_chunks} chunks), "
        f"removed {len(removed)} file(s). Total indexed: {collection.count()} chunks."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally ingest documents into ChromaDB.")
    parser.add_argument("--rebuild", action="store_true", help="Force full re-index (keeps OCR cache).")
    args = parser.parse_args()
    build_index(force_rebuild=args.rebuild)


if __name__ == "__main__":
    main()