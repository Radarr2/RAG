import argparse
import hashlib
import io
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chromadb
import ollama
import pymupdf
from PIL import Image, ImageOps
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
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
EMBED_BATCH_SIZE = 32
_MAX_OCR_IMAGE_DIM = 2048
_PDF_MIN_IMAGE_PT = 24.0

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>\s*")
_CODE_FENCE_RE = re.compile(r"(```[\s\S]*?```)")
_HEADING_ONLY_RE = re.compile(r"^#{1,6}\s+[^\n]+$")
_LEADING_PARTIAL_WORD_RE = re.compile(r"^\S*\s+")
_WS_RE = re.compile(r"\s+")
_SOFT_HYPHEN_RE = re.compile(r"[\u00ad\x00]")
_BROKEN_WORD_RE = re.compile(r"([a-zäöüß])-\r?\n([a-zäöüß])")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")

SEPARATORS = [
    re.compile(r"\n(?=#{1,6}\s)"),  # Markdown headings
    re.compile(r"\n\s*\n"),         # Paragraphs, lists, tables
    re.compile(r"\n"),              # Line breaks
    re.compile(                     # Sentence boundaries (protects DE/EN abbrevs & ordinals)
        r"(?<!\b[A-Za-zÄÖÜäöüß\d]\.)"
        r"(?<!\b\d\d\.)"
        r"(?<!\b(?:Nr|Dr|ca|vs|Eq|St|Gl)\.)"
        r"(?<!\b(?:Abb|bzw|usw|Fig|vgl|etc|Abs|Kap|Def|Tab)\.)"
        r"(?<!\b(?:Prof|Satz)\.)"
        r"(?<=[.!?])\s+"
    ),
    re.compile(r"\s+"),             # Word boundaries
]

OCR_PROMPT = (
    "Transcribe all printed text, handwritten notes, formulas, and diagram labels "
    "from this image verbatim in their original language (e.g., German). Preserve "
    "headings, bullet points, and tables as Markdown. Do NOT summarize, translate, "
    "or correct spelling. If the image is purely decorative with no meaningful "
    "text or diagram, return an empty string. Mark genuinely illegible words as "
    "[unleserlich]."
)

_THREAD_LOCAL = threading.local()


def _get_ollama_client() -> ollama.Client:
    client = getattr(_THREAD_LOCAL, "ollama_client", None)
    if client is None:
        client = ollama.Client()
        _THREAD_LOCAL.ollama_client = client
    return client


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _clean_pdf_text(text: str) -> str:
    text = _SOFT_HYPHEN_RE.sub("", text)
    text = _BROKEN_WORD_RE.sub(r"\1\2", text)
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def _prepare_ocr_image(raw: bytes) -> bytes:
    """Fix EXIF rotation and cap oversized photos for faster, cleaner VLM OCR."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            exif = img.getexif()
            needs_rotate = exif.get(274, 1) != 1
            needs_resize = max(img.size) > _MAX_OCR_IMAGE_DIM
            if not needs_rotate and not needs_resize:
                return raw

            if needs_rotate:
                img = ImageOps.exif_transpose(img)
            if needs_resize:
                img.thumbnail(
                    (_MAX_OCR_IMAGE_DIM, _MAX_OCR_IMAGE_DIM),
                    Image.Resampling.LANCZOS,
                )

            if img.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                rgba = img.convert("RGBA")
                bg.paste(rgba, mask=rgba.getchannel("A"))
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            out = io.BytesIO()
            img.save(out, format="PNG", optimize=True)
            return out.getvalue()
    except Exception:
        return raw


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262_144), b""):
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
    key = _ocr_cache_key(img_bytes)
    cache_file = OCR_CACHE_DIR / f"{key}.txt"

    if cache_file.is_file():
        return cache_file.read_text(encoding="utf-8")

    if label:
        print(f"  OCR: {label}...")
    res = _get_ollama_client().chat(
        model=CHAT_MODEL,
        think=False,
        options={"temperature": 0},
        messages=[{"role": "user", "content": OCR_PROMPT, "images": [img_bytes]}],
    )
    text = strip_think(res["message"]["content"])
    _atomic_write_text(cache_file, text)
    return text


def _ocr_images(images: list[tuple[bytes, str]]) -> list[str]:
    if not images:
        return []
    if OCR_WORKERS < 1:
        raise ValueError("OCR_WORKERS must be at least one.")

    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    result_by_key: dict[str, str] = {}
    uncached: dict[str, tuple[bytes, str]] = {}
    image_keys: list[str] = []

    for img_bytes, label in images:
        key = _ocr_cache_key(img_bytes)
        image_keys.append(key)
        if key in result_by_key or key in uncached:
            continue
        cache_file = OCR_CACHE_DIR / f"{key}.txt"
        if cache_file.is_file():
            result_by_key[key] = cache_file.read_text(encoding="utf-8")
        else:
            uncached[key] = (img_bytes, label)

    if uncached:
        items = list(uncached.items())
        if OCR_WORKERS == 1 or len(items) == 1:
            for key, (img_bytes, label) in items:
                result_by_key[key] = ocr_image_bytes(img_bytes, label)
        else:
            def _run(item: tuple[str, tuple[bytes, str]]) -> tuple[str, str]:
                k, (b, lbl) = item
                return k, ocr_image_bytes(b, lbl)

            with ThreadPoolExecutor(max_workers=min(OCR_WORKERS, len(items))) as pool:
                for key, text in pool.map(_run, items):
                    result_by_key[key] = text

    return [result_by_key[key] for key in image_keys]


def _recursive_split(
    text: str, separators: list[re.Pattern[str]], max_size: int
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_size:
        return [text]

    for idx, sep in enumerate(separators):
        parts = [p.strip() for p in sep.split(text) if p.strip()]
        if len(parts) > 1:
            units: list[str] = []
            next_seps = separators[idx + 1 :]
            for part in parts:
                if len(part) <= max_size:
                    units.append(part)
                else:
                    units.extend(_recursive_split(part, next_seps, max_size))
            return units

    return [text[i : i + max_size] for i in range(0, len(text), max_size)]


def _merge_orphan_headings(units: list[str], max_size: int) -> list[str]:
    if len(units) < 2:
        return units
    merged: list[str] = []
    i = 0
    while i < len(units):
        if _HEADING_ONLY_RE.match(units[i]) and i + 1 < len(units):
            combined = f"{units[i]}\n\n{units[i + 1]}"
            if len(combined) <= max_size:
                merged.append(combined)
                i += 2
                continue
        merged.append(units[i])
        i += 1
    return merged


def _extract_atomic_units(text: str, max_size: int) -> list[str]:
    units: list[str] = []
    for seg in _CODE_FENCE_RE.split(text):
        stripped = seg.strip()
        if not stripped:
            continue
        if stripped.startswith("```") and stripped.endswith("```") and len(stripped) <= max_size:
            units.append(stripped)
        else:
            units.extend(_recursive_split(stripped, SEPARATORS, max_size))
    return _merge_orphan_headings(units, max_size)


def chunk_text(text: str, context_header: str = "", **base_meta) -> list[dict]:
    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE.")

    prefix = f"{context_header}\n" if context_header else ""
    body_limit = max(CHUNK_SIZE - len(prefix), 150)
    overlap_limit = min(CHUNK_OVERLAP, body_limit - 1)

    units = _extract_atomic_units(text, body_limit)
    if not units:
        return []

    chunks: list[dict] = []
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
                overlap_units.append(prev)
                overlap_len += added
            else:
                break
        overlap_units.reverse()

        if not overlap_units and overlap_limit > 0:
            tail = current[-1][-overlap_limit:]
            tail = _LEADING_PARTIAL_WORD_RE.sub("", tail).strip()
            if tail:
                overlap_units = [tail]
                overlap_len = len(tail)

        unit_len = len(unit)
        while overlap_units and overlap_len + 2 + unit_len > body_limit:
            dropped = overlap_units.pop(0)
            overlap_len -= len(dropped) + (2 if overlap_units else 0)

        current = overlap_units + [unit]
        current_len = (overlap_len + 2 + unit_len) if overlap_units else unit_len

    if current:
        chunks.append(
            {
                "text": prefix + "\n\n".join(current),
                "metadata": {**base_meta, "chunk_index": len(chunks)},
            }
        )

    return chunks


def _rects_union_area(rects: list[pymupdf.Rect]) -> float:
    if not rects:
        return 0.0
    xs = sorted({r.x0 for r in rects} | {r.x1 for r in rects})
    total = 0.0
    for x0, x1 in zip(xs, xs[1:]):
        if x1 <= x0:
            continue
        ys = sorted((r.y0, r.y1) for r in rects if r.x0 < x1 and r.x1 > x0)
        if not ys:
            continue
        cur_y0, cur_y1 = ys[0]
        covered_y = 0.0
        for y0, y1 in ys[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += (x1 - x0) * covered_y
    return total


def _page_image_ratio(page: pymupdf.Page, ignored_xrefs: set[int]) -> float:
    page_area = max(page.rect.width, 0.0) * max(page.rect.height, 0.0)
    if page_area <= 0:
        return 0.0
    rects: list[pymupdf.Rect] = []
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref", 0)
        if xref and xref in ignored_xrefs:
            continue
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if rect.is_empty:
            continue
        if rect.width < _PDF_MIN_IMAGE_PT or rect.height < _PDF_MIN_IMAGE_PT:
            continue
        rects.append(rect)
    return min(_rects_union_area(rects) / page_area, 1.0)


def extract_pdf(path: Path, source: str) -> list[dict]:
    page_texts: list[tuple[int, str]] = []
    pending_images: list[tuple[bytes, str]] = []
    pending_pages: list[int] = []

    with pymupdf.open(path) as doc:
        repeated_xrefs: set[int] = set()
        if len(doc) >= 4:
            xref_counts: Counter[int] = Counter()
            for page in doc:
                page_xrefs = {
                    info["xref"]
                    for info in page.get_image_info(xrefs=True)
                    if info.get("xref", 0) > 0
                }
                xref_counts.update(page_xrefs)
            repeated_xrefs = {x for x, cnt in xref_counts.items() if cnt >= 3}

        for page_num, page in enumerate(doc, start=1):
            page_text = _clean_pdf_text(page.get_text("text"))
            needs_ocr = not page_text or (
                len(page_text) < PDF_MIN_TEXT_CHARS
                and _page_image_ratio(page, repeated_xrefs) >= PDF_IMAGE_AREA_RATIO
            )
            if needs_ocr:
                pix = page.get_pixmap(dpi=OCR_DPI)
                pending_images.append((pix.tobytes("png"), f"{source} (p. {page_num})"))
                pending_pages.append(page_num)
            page_texts.append((page_num, page_text))

    ocr_text_by_page = (
        dict(zip(pending_pages, _ocr_images(pending_images)))
        if pending_images
        else {}
    )

    chunks: list[dict] = []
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


def _shape_sort_key(shape) -> tuple[int, int]:
    try:
        top = shape.top if shape.top is not None else 10**12
        left = shape.left if shape.left is not None else 10**12
        return (round(top / 150_000), left)
    except Exception:
        return (10**12, 10**12)


def _iter_shapes(shapes):
    for shape in sorted(shapes, key=_shape_sort_key):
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
    slides_data: list[tuple[int, str, list[tuple[str, str | tuple[str, bytes]]]]] = []
    slide_counts: Counter[str] = Counter()

    for slide_num, slide in enumerate(prs.slides, start=1):
        title_shape = slide.shapes.title
        title_id = title_shape.shape_id if title_shape else None
        slide_title = (
            _WS_RE.sub(" ", title_shape.text).strip()
            if title_shape and title_shape.has_text_frame
            else ""
        )

        parts: list[tuple[str, str | tuple[str, bytes]]] = []
        seen_shas_on_slide: set[str] = set()

        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame and shape.shape_id != title_id:
                lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                if lines:
                    parts.append(("text", "\n".join(lines)))

            if shape.has_table:
                rows = []
                for r_idx, row in enumerate(shape.table.rows):
                    cells = [
                        cell.text.strip().replace("\n", " ").replace("|", "\\|")
                        for cell in row.cells
                    ]
                    rows.append("| " + " | ".join(cells) + " |")
                    if r_idx == 0:
                        rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
                if rows:
                    parts.append(("text", "\n".join(rows)))

            if PPTX_OCR_IMAGES:
                pic = _safe_picture_blob(shape)
                if pic:
                    seen_shas_on_slide.add(pic[0])
                    parts.append(("image", pic))

        if seen_shas_on_slide:
            slide_counts.update(seen_shas_on_slide)

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(("text", f"[Speaker Notes]\n{notes}"))

        slides_data.append((slide_num, slide_title, parts))

    repeated_logos = (
        {sha for sha, cnt in slide_counts.items() if cnt >= 3}
        if PPTX_OCR_IMAGES and len(prs.slides) >= 4
        else set()
    )

    pending_images: list[tuple[bytes, str]] = []
    image_slots: list[tuple[int, int]] = []
    for s_idx, (slide_num, _, parts) in enumerate(slides_data):
        for p_idx, (kind, value) in enumerate(parts):
            if kind == "image":
                sha, blob = value  # type: ignore[misc]
                if sha not in repeated_logos:
                    image_slots.append((s_idx, p_idx))
                    pending_images.append((blob, f"{source} (slide {slide_num} img)"))

    ocr_by_slot = (
        dict(zip(image_slots, _ocr_images(pending_images)))
        if pending_images
        else {}
    )

    chunks: list[dict] = []
    for s_idx, (slide_num, slide_title, parts) in enumerate(slides_data):
        slide_parts: list[str] = []
        for p_idx, (kind, value) in enumerate(parts):
            if kind == "text":
                slide_parts.append(value)  # type: ignore[arg-type]
            else:
                ocr_text = ocr_by_slot.get((s_idx, p_idx), "")
                if ocr_text:
                    slide_parts.append(f"[Bildinhalt]\n{ocr_text}")

        slide_text = "\n\n".join(slide_parts).strip() or slide_title
        if slide_text:
            header = f"[Quelle: {source} | Folie {slide_num}"
            if slide_title:
                header += f" | {slide_title}"
            header += "]"
            meta: dict[str, str | int] = {"source": source, "slide": slide_num}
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
    if suffix in IMAGE_EXTS:
        img_bytes = _prepare_ocr_image(path.read_bytes())
        extracted = ocr_image_bytes(img_bytes, label=source)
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
    client = _get_ollama_client()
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
        embeddings = client.embed(model=EMBED_MODEL, input=prefixed)["embeddings"]
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metas,
        )


def _load_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        return {"config": {}, "files": {}}
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        print("Warning: corrupt manifest detected; forcing rebuild.")
    return {"config": {}, "files": {}}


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

    manifest = _load_manifest()
    cfg = current_index_config()
    config_changed = manifest.get("config") != cfg

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = None
    if not force_rebuild and not config_changed:
        try:
            collection = client.get_collection(name=COLLECTION_NAME)
        except (chromadb.errors.NotFoundError, ValueError):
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
        _atomic_write_text(
            MANIFEST_PATH,
            json.dumps({"config": cfg, "files": new_files}, indent=2, ensure_ascii=False),
        )
        print(f"Index up to date ({collection.count()} chunks across {len(disk_files)} files).")
        return

    # Phase 1: Extract all documents & run all VLM OCR consecutively (avoids VRAM thrashing)
    image_rels = [rel for rel in to_index if disk_files[rel].suffix.lower() in IMAGE_EXTS]
    other_rels = [rel for rel in to_index if disk_files[rel].suffix.lower() not in IMAGE_EXTS]

    extracted_by_file: list[tuple[str, list[dict]]] = []

    if image_rels:
        for rel in image_rels:
            print(f"Indexing: {rel}")
        prepared = [
            (_prepare_ocr_image(disk_files[rel].read_bytes()), rel)
            for rel in image_rels
        ]
        ocr_texts = _ocr_images(prepared)
        for rel, extracted in zip(image_rels, ocr_texts):
            chunks = (
                chunk_text(extracted, context_header=f"[Quelle: {rel}]", source=rel)
                if extracted
                else []
            )
            extracted_by_file.append((rel, chunks))

    for rel in other_rels:
        print(f"Indexing: {rel}")
        chunks = extract_file(disk_files[rel], source=rel)
        extracted_by_file.append((rel, chunks))

    # Phase 2: Delete stale entries & embed/upsert all chunks consecutively
    for rel in removed:
        print(f"Removing deleted file: {rel}")
        collection.delete(where={"source": rel})

    all_new_chunks: list[dict] = []
    for rel, chunks in extracted_by_file:
        if not full_rebuild:
            collection.delete(where={"source": rel})
        all_new_chunks.extend(chunks)

    if all_new_chunks:
        add_chunks(collection, all_new_chunks)

    _atomic_write_text(
        MANIFEST_PATH,
        json.dumps({"config": cfg, "files": new_files}, indent=2, ensure_ascii=False),
    )
    print(
        f"Done: updated {len(to_index)} file(s) (+{len(all_new_chunks)} chunks), "
        f"removed {len(removed)} file(s). Total indexed: {collection.count()} chunks."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally ingest documents into ChromaDB.")
    parser.add_argument("--rebuild", action="store_true", help="Force full re-index (keeps OCR cache).")
    args = parser.parse_args()
    build_index(force_rebuild=args.rebuild)


if __name__ == "__main__":
    main()