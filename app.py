import contextlib
import html
import io
import re
from pathlib import Path

import chromadb
import ollama
import pymupdf
import streamlit as st
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from ask import (
    SYSTEM_PROMPT,
    build_bm25,
    extract_image_search_query,
    format_citation,
    hybrid_retrieve,
    rewrite_query,
    strip_think,
)
from config import (
    CHAT_MODEL,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DB_DIR,
    DOCS_DIR,
    EMBED_MODEL,
    MAX_COSINE_DISTANCE,
    MAX_HISTORY_TURNS,
    TOP_K,
)
from ingest import RASTER_IMG_EXTS, SUPPORTED_EXTS, build_index

st.set_page_config(
    page_title="Local Hybrid RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .rag-mark { background: #ffe58f; color: #1f1f1f; padding: 1px 3px; border-radius: 3px; }
    .rag-pre {
        white-space: pre-wrap; word-wrap: break-word; font-family: ui-monospace, Consolas, monospace;
        font-size: 0.86rem; line-height: 1.5; background: rgba(128,128,128,0.08);
        padding: 0.85rem; border-radius: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Cached Retrieval & File Rendering ---
@st.cache_resource(show_spinner="Lade ChromaDB & BM25-Index...")
def load_retriever():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        return None

    stored = collection.get(include=["documents", "metadatas"])
    all_ids = stored["ids"]
    all_docs = stored["documents"]
    all_metas = stored["metadatas"]
    if not all_ids:
        return None

    doc_lookup = {
        doc_id: (doc, meta)
        for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)
    }
    bm25 = build_bm25(all_ids, all_docs)
    return collection, bm25, all_ids, doc_lookup


def resolve_doc_path(source: str) -> Path | None:
    docs_root = DOCS_DIR.resolve()
    candidate = (docs_root / source).resolve()
    try:
        candidate.relative_to(docs_root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def strip_chunk_header(chunk_text: str) -> str:
    if chunk_text.startswith("[Quelle:"):
        parts = chunk_text.split("\n", 1)
        return parts[1].strip() if len(parts) > 1 else ""
    return chunk_text.strip()


@st.cache_data(show_spinner=False)
def render_pdf_page(
    path_str: str, _mtime: float, page_num: int, highlight_text: str
) -> tuple[bytes, int, int]:
    """Render a PDF page to PNG bytes, highlighting matching text snippets."""
    _ = _mtime
    with pymupdf.open(path_str) as doc:
        total = len(doc)
        safe_page = max(1, min(page_num, total))
        page = doc[safe_page - 1]
        highlights = 0

        if highlight_text:
            body = strip_chunk_header(highlight_text)
            fragments = [
                re.sub(r"\s+", " ", line).strip()
                for line in body.splitlines()
                if len(line.strip()) >= 20
            ]
            if not fragments and len(body) >= 12:
                fragments = [re.sub(r"\s+", " ", body)[:80]]

            for frag in fragments[:8]:
                rects = page.search_for(frag[:90])
                if not rects and len(frag) > 45:
                    rects = page.search_for(frag[:45])
                for rect in rects[:2]:
                    page.add_highlight_annot(rect)
                    highlights += 1

        pix = page.get_pixmap(dpi=150, annots=True)
        return pix.tobytes("png"), total, highlights


def _iter_pptx_shapes(shapes):
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_pptx_shapes(shape.shapes)
        else:
            yield shape


@st.cache_data(show_spinner=False)
def read_pptx_slide(path_str: str, _mtime: float, slide_num: int) -> dict:
    _ = _mtime
    prs = Presentation(path_str)
    total = len(prs.slides)
    safe_slide = max(1, min(slide_num, total))
    slide = prs.slides[safe_slide - 1]

    title_shape = slide.shapes.title
    title = (
        re.sub(r"\s+", " ", title_shape.text).strip()
        if title_shape and title_shape.has_text_frame
        else ""
    )

    blocks: list[tuple[str, str]] = []
    images: list[bytes] = []
    for shape in _iter_pptx_shapes(slide.shapes):
        if shape.has_text_frame:
            lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
            text = "\n".join(lines)
            if text and text != title:
                blocks.append(("text", text))
        if shape.has_table:
            rows = []
            for r_idx, row in enumerate(shape.table.rows):
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                rows.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
            if rows:
                blocks.append(("table", "\n".join(rows)))
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                img = shape.image
                if img.ext.lower() in RASTER_IMG_EXTS:
                    images.append(img.blob)
            except Exception:
                pass

    notes = ""
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
        notes = slide.notes_slide.notes_text_frame.text.strip()

    return {
        "slide": safe_slide,
        "total": total,
        "title": title,
        "blocks": blocks,
        "images": images,
        "notes": notes,
    }


# --- Viewer State Callbacks ---
def open_viewer(
    source: str,
    page: int | None = None,
    slide: int | None = None,
    hit: dict | None = None,
) -> None:
    st.session_state.viewer = {
        "source": source,
        "page": page or 1,
        "cited_page": page,
        "slide": slide or 1,
        "cited_slide": slide,
        "hit": hit,
    }


def close_viewer() -> None:
    st.session_state.viewer = None


def step_viewer(field: str, delta: int, total: int) -> None:
    if st.session_state.viewer:
        current = st.session_state.viewer.get(field, 1)
        st.session_state.viewer[field] = max(1, min(current + delta, total))


def short_cite_label(meta: dict) -> str:
    name = Path(meta["source"]).name
    if len(name) > 26:
        name = name[:23] + "..."
    if "page" in meta:
        return f"📄 {name} · S. {meta['page']}"
    if "slide" in meta:
        return f"📊 {name} · Folie {meta['slide']}"
    return f"📎 {name} · #{meta['chunk_index']}"


# --- Indexing & Streaming ---
def run_indexing(uploaded_files, force_rebuild: bool = False) -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    saved = []
    for uf in uploaded_files or []:
        safe_name = Path(uf.name).name
        (DOCS_DIR / safe_name).write_bytes(uf.getvalue())
        saved.append(safe_name)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if saved:
            print(f"Gespeichert in docs/: {', '.join(saved)}")
        build_index(force_rebuild=force_rebuild)

    st.session_state.last_index_log = buf.getvalue().strip()
    if saved:
        st.session_state.uploader_key += 1
    load_retriever.clear()


def ollama_text_stream(messages: list[dict]):
    buffer = ""
    in_think = False
    started = False

    for part in ollama.chat(
        model=CHAT_MODEL, think=False, messages=messages, stream=True
    ):
        token = part["message"].get("content", "")
        if not token:
            continue

        if not started:
            buffer += token
            stripped = buffer.lstrip()
            if not stripped:
                continue
            if "<think>" in stripped:
                started = True
                if "</think>" in buffer:
                    after = buffer.split("</think>", 1)[1].lstrip()
                    if after:
                        yield after
                    buffer = ""
                    in_think = False
                else:
                    in_think = True
            elif len(stripped) >= 7 or not "<think>".startswith(stripped):
                yield buffer
                buffer = ""
                started = True
        elif in_think:
            buffer += token
            if "</think>" in buffer:
                after = buffer.split("</think>", 1)[1].lstrip()
                if after:
                    yield after
                buffer = ""
                in_think = False
        else:
            yield token

    if buffer and not in_think:
        yield buffer


# --- UI Components ---
def render_citations(hits: list[dict], msg_idx: int, search_query: str | None = None) -> None:
    if hits:
        st.caption("Quellen (klicken für Vorschau):")
        cols_per_row = min(len(hits), 2 if st.session_state.viewer else 4)
        for row_start in range(0, len(hits), cols_per_row):
            row_hits = hits[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for offset, hit in enumerate(row_hits):
                hit_idx = row_start + offset
                meta = hit["metadata"]
                cols[offset].button(
                    short_cite_label(meta),
                    key=f"cite_{msg_idx}_{hit_idx}",
                    help=f"Öffne {format_citation(meta)} im Viewer",
                    use_container_width=True,
                    on_click=open_viewer,
                    kwargs={
                        "source": meta["source"],
                        "page": meta.get("page"),
                        "slide": meta.get("slide"),
                        "hit": hit,
                    },
                )

    with st.expander(f"Retrieval-Details ({len(hits)} Chunks · Hybrid RRF)", expanded=False):
        if search_query:
            st.caption(f"Suchanfrage: `{search_query}`")
        if not hits:
            st.info("Keine passenden Dokument-Chunks gefunden.")
            return

        for rank, hit in enumerate(hits, start=1):
            meta = hit["metadata"]
            tag = format_citation(meta)
            vec_str = (
                f"Vec #{hit['vec_rank']} (cos {hit['vec_dist']:.4f})"
                if hit["vec_rank"] is not None
                else "Vec: —"
            )
            bm25_str = (
                f"BM25 #{hit['bm25_rank']} ({hit['bm25_score']:.2f})"
                if hit["bm25_rank"] is not None
                else "BM25: —"
            )
            c1, c2 = st.columns([4, 1])
            c1.markdown(
                f"**#{rank} `{tag}`**  \nRRF `{hit['rrf_score']:.4f}` · {vec_str} · {bm25_str}"
            )
            c2.button(
                "Ansehen",
                key=f"rrf_open_{msg_idx}_{rank}",
                use_container_width=True,
                on_click=open_viewer,
                kwargs={
                    "source": meta["source"],
                    "page": meta.get("page"),
                    "slide": meta.get("slide"),
                    "hit": hit,
                },
            )
            st.code(hit["text"], language=None)


def render_source_viewer(viewer: dict) -> None:
    source = viewer["source"]
    hit = viewer.get("hit")
    file_path = resolve_doc_path(source)

    header_col, dl_col, close_col = st.columns([5, 1.5, 1])
    header_col.subheader(Path(source).name)
    if file_path:
        dl_col.download_button(
            "⬇ Datei",
            data=file_path.read_bytes(),
            file_name=file_path.name,
            use_container_width=True,
            key="viewer_download_btn",
        )
    close_col.button("✕", on_click=close_viewer, help="Viewer schließen", use_container_width=True)
    st.caption(f"Pfad: `docs/{source}`")

    if not file_path:
        st.error(f"Datei nicht gefunden: `docs/{source}`")
        return

    tab_doc, tab_chunk = st.tabs(["Dokumentansicht", "Zitierter Chunk"])

    with tab_doc:
        suffix = file_path.suffix.lower()
        mtime = file_path.stat().st_mtime

        if suffix == ".pdf":
            is_cited_page = hit is not None and viewer["page"] == viewer.get("cited_page")
            hl_text = hit["text"] if is_cited_page else ""
            png_bytes, total_pages, hl_count = render_pdf_page(
                str(file_path), mtime, viewer["page"], hl_text
            )
            nav1, nav2, nav3 = st.columns([1, 2, 1])
            nav1.button(
                "◀ Zurück",
                disabled=viewer["page"] <= 1,
                on_click=step_viewer,
                args=("page", -1, total_pages),
                use_container_width=True,
            )
            badge = " · markiert" if hl_count > 0 else ""
            nav2.markdown(
                f"<div style='text-align:center; padding-top:6px;'>"
                f"<strong>Seite {viewer['page']} / {total_pages}</strong>{badge}</div>",
                unsafe_allow_html=True,
            )
            nav3.button(
                "Weiter ▶",
                disabled=viewer["page"] >= total_pages,
                on_click=step_viewer,
                args=("page", 1, total_pages),
                use_container_width=True,
            )
            with st.container(height=570, border=True):
                st.image(png_bytes, use_container_width=True)

        elif suffix == ".pptx":
            slide_data = read_pptx_slide(str(file_path), mtime, viewer["slide"])
            total_slides = slide_data["total"]
            nav1, nav2, nav3 = st.columns([1, 2, 1])
            nav1.button(
                "◀ Zurück",
                disabled=slide_data["slide"] <= 1,
                on_click=step_viewer,
                args=("slide", -1, total_slides),
                use_container_width=True,
            )
            is_cited = hit is not None and slide_data["slide"] == viewer.get("cited_slide")
            badge = " · zitiert" if is_cited else ""
            nav2.markdown(
                f"<div style='text-align:center; padding-top:6px;'>"
                f"<strong>Folie {slide_data['slide']} / {total_slides}</strong>{badge}</div>",
                unsafe_allow_html=True,
            )
            nav3.button(
                "Weiter ▶",
                disabled=slide_data["slide"] >= total_slides,
                on_click=step_viewer,
                args=("slide", 1, total_slides),
                use_container_width=True,
            )
            with st.container(height=570, border=True):
                if slide_data["title"]:
                    st.markdown(f"### {slide_data['title']}")
                if not slide_data["blocks"] and not slide_data["images"]:
                    st.caption("(Kein Text oder Bild auf dieser Folie)")
                for _, content in slide_data["blocks"]:
                    st.markdown(content)
                for img_blob in slide_data["images"]:
                    st.image(img_blob, use_container_width=True)
                if slide_data["notes"]:
                    st.info(f"**Speaker Notes**\n\n{slide_data['notes']}")

        elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            with st.container(height=620, border=True):
                st.image(str(file_path), use_container_width=True)

        elif suffix in {".txt", ".md"}:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            chunk_body = strip_chunk_header(hit["text"]) if hit else ""
            with st.container(height=620, border=True):
                if suffix == ".md":
                    if chunk_body and chunk_body in raw_text:
                        before, after = raw_text.split(chunk_body, 1)
                        if before.strip():
                            st.markdown(before)
                        st.warning(f"**Zitierte Stelle:**\n\n{chunk_body}")
                        if after.strip():
                            st.markdown(after)
                    else:
                        st.markdown(raw_text)
                else:
                    escaped = html.escape(raw_text)
                    if chunk_body:
                        esc_chunk = html.escape(chunk_body)
                        if esc_chunk in escaped:
                            escaped = escaped.replace(
                                esc_chunk,
                                f"<mark class='rag-mark'>{esc_chunk}</mark>",
                                1,
                            )
                    st.markdown(f"<div class='rag-pre'>{escaped}</div>", unsafe_allow_html=True)
        else:
            st.info("Für diesen Dateityp ist keine Vorschau verfügbar.")

    with tab_chunk:
        if not hit:
            st.info("Datei direkt aus der Seitenleiste geöffnet (kein einzelner Chunk ausgewählt).")
        else:
            meta = hit["metadata"]
            st.markdown(f"**Zitat:** `{format_citation(meta)}`")
            m1, m2, m3 = st.columns(3)
            m1.metric("RRF Score", f"{hit['rrf_score']:.4f}")
            m2.metric(
                "Cosine Dist.",
                f"{hit['vec_dist']:.4f}" if hit["vec_dist"] is not None else "—",
            )
            m3.metric(
                "BM25 Score",
                f"{hit['bm25_score']:.2f}" if hit["bm25_score"] is not None else "—",
            )
            st.code(hit["text"], language=None)


# --- Session State Defaults ---
st.session_state.setdefault("ui_messages", [])
st.session_state.setdefault("llm_history", [])
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("last_index_log", "")
st.session_state.setdefault("viewer", None)

retriever = load_retriever()

# --- Sidebar ---
with st.sidebar:
    st.title("📚 Local RAG")
    if retriever:
        _, _, all_ids, _ = retriever
        st.success(f"**{len(all_ids)} Chunks** aktiv · `{CHAT_MODEL}`")
    else:
        st.warning("Noch kein Index vorhanden.")

    st.caption(
        f"Embed: `{EMBED_MODEL}` · Chunk: {CHUNK_SIZE}/{CHUNK_OVERLAP} · Top-K: {TOP_K}"
    )

    uploaded = st.file_uploader(
        "Dokumente hinzufügen",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTS)],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    c1, c2 = st.columns(2)
    if c1.button("Indexieren", type="primary", use_container_width=True):
        try:
            with st.spinner("Indexiere Änderungen..."):
                run_indexing(uploaded, force_rebuild=False)
            st.rerun()
        except Exception as err:
            st.error(f"Indexierungsfehler: {err}")
    if c2.button("Neu aufbauen", use_container_width=True):
        try:
            with st.spinner("Baue Index komplett neu auf..."):
                run_indexing(uploaded, force_rebuild=True)
            st.rerun()
        except Exception as err:
            st.error(f"Indexierungsfehler: {err}")

    if st.session_state.last_index_log:
        with st.expander("Letztes Index-Log", expanded=False):
            st.code(st.session_state.last_index_log, language=None)

    doc_files = (
        sorted(
            p.relative_to(DOCS_DIR).as_posix()
            for p in DOCS_DIR.rglob("*")
            if p.is_file()
            and not p.name.startswith("~$")
            and p.suffix.lower() in SUPPORTED_EXTS
        )
        if DOCS_DIR.exists()
        else []
    )
    with st.expander(f"Dateien in docs/ ({len(doc_files)})", expanded=False):
        if not doc_files:
            st.caption("Ordner ist leer.")
        for idx, rel in enumerate(doc_files):
            st.button(
                f"📄 {rel}",
                key=f"doc_open_{idx}",
                use_container_width=True,
                on_click=open_viewer,
                kwargs={"source": rel},
            )

    st.divider()
    if st.button("🗑 Chat leeren", use_container_width=True):
        st.session_state.ui_messages.clear()
        st.session_state.llm_history.clear()
        st.session_state.viewer = None
        st.rerun()

# --- Main Workspace (Dynamic Split Pane) ---
if st.session_state.viewer:
    col_chat, col_viewer = st.columns([1.1, 1], gap="large")
else:
    col_chat = st.container()
    col_viewer = None

with col_chat:
    chat_box = st.container(height=640, border=False)
    with chat_box:
        if retriever is None:
            st.info("Lade links Dateien hoch und klicke auf **Indexieren**, um zu starten.")
        elif not st.session_state.ui_messages:
            st.markdown(
                "### Frag deine Unterlagen\n"
                "Stelle Fragen zu deinen PDFs, Folien oder Notizen — oder hänge über das "
                "Büroklammer-Symbol ein Foto/Handschrift an. Klicke auf eine Quelle unter "
                "der Antwort, um die Datei direkt hier im Fenster zu öffnen."
            )

        for idx, msg in enumerate(st.session_state.ui_messages):
            with st.chat_message(msg["role"]):
                for img_bytes in msg.get("images", []):
                    st.image(img_bytes, width=300)
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "hits" in msg:
                    render_citations(msg["hits"], idx, msg.get("search_query"))

    submission = st.chat_input(
        "Frage stellen oder Bild/Handschrift anhängen...",
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg", "webp"],
        disabled=retriever is None,
    )

if col_viewer is not None:
    with col_viewer:
        render_source_viewer(st.session_state.viewer)

# --- Handle New Submission ---
if submission and retriever is not None:
    collection, bm25, all_ids, doc_lookup = retriever
    attached_bytes = [f.getvalue() for f in submission.files]
    question = submission.text.strip()
    if not question and attached_bytes:
        question = "Transkribiere und erkläre dieses Bild anhand des Kontexts."

    if question:
        st.session_state.ui_messages.append(
            {"role": "user", "content": question, "images": attached_bytes}
        )
        with chat_box:
            with st.chat_message("user"):
                for img_bytes in attached_bytes:
                    st.image(img_bytes, width=300)
                st.markdown(question)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Suche relevante Stellen..."):
                        if attached_bytes:
                            search_query = extract_image_search_query(
                                attached_bytes, question
                            )
                        else:
                            search_query = rewrite_query(
                                question, st.session_state.llm_history
                            )

                        hits = hybrid_retrieve(
                            search_query=search_query,
                            collection=collection,
                            bm25=bm25,
                            all_ids=all_ids,
                            doc_lookup=doc_lookup,
                        )

                    shown_query = (
                        search_query
                        if (attached_bytes or search_query != question)
                        else None
                    )

                    if not hits and not attached_bytes:
                        answer = (
                            f"Keine ausreichend relevanten Textstellen gefunden "
                            f"(Cosine-Limit: {MAX_COSINE_DISTANCE})."
                        )
                        st.markdown(answer)
                    else:
                        context_blocks = [
                            f"{format_citation(h['metadata'])}\n{h['text']}"
                            for h in hits
                        ]
                        context_str = (
                            "\n\n---\n\n".join(context_blocks)
                            if context_blocks
                            else "(Kein passender Dokumentkontext)"
                        )
                        user_turn = f"Context:\n{context_str}\n\nQuestion: {question}"

                        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                        messages.extend(
                            st.session_state.llm_history[-(MAX_HISTORY_TURNS * 2) :]
                        )
                        user_msg: dict = {"role": "user", "content": user_turn}
                        if attached_bytes:
                            user_msg["images"] = attached_bytes
                        messages.append(user_msg)

                        streamed = st.write_stream(ollama_text_stream(messages))
                        answer = strip_think(
                            streamed
                            if isinstance(streamed, str)
                            else "".join(map(str, streamed))
                        )

                        st.session_state.llm_history.append(
                            {"role": "user", "content": question}
                        )
                        st.session_state.llm_history.append(
                            {"role": "assistant", "content": answer}
                        )

                    st.session_state.ui_messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "hits": hits,
                            "search_query": shown_query,
                        }
                    )
                    new_msg_idx = len(st.session_state.ui_messages) - 1
                    render_citations(hits, new_msg_idx, shown_query)
                except Exception as err:
                    st.exception(err)