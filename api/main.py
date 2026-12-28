"""RESTful API TanyaPDF (FastAPI) untuk deployment di Hugging Face Spaces (Docker SDK)."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf as fitz
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.rag import DEFAULT_MODEL, TanyaPDFGenerator, answer_question
from src.retriever import DocumentRetriever, Embedder, build_or_load_embeddings

load_dotenv()

# Konfigurasi final hasil evaluasi TanyaPDF (dikunci pada eval-final-v6)
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
LLM_MODEL = os.getenv("LLM_MODEL", DEFAULT_MODEL)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
MIN_WORDS = int(os.getenv("MIN_WORDS", "5"))
TOP_K = int(os.getenv("TOP_K", "5"))

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "250"))
MAX_UPLOADED_DOCS = int(os.getenv("MAX_UPLOADED_DOCS", "12"))

SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", "data/samples"))
SAMPLE_CACHE_DIR = Path(os.getenv("SAMPLE_CACHE_DIR", "/tmp/tanyapdf_sample_cache"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/tmp/tanyapdf_uploads"))


@dataclass
class DocEntry:
    doc_id: str
    title: str
    filename: str
    is_sample: bool
    total_pages: int
    skipped_pages: int
    total_chunks: int
    file_path: Path
    chunks: list[dict[str, Any]]
    embeddings: np.ndarray
    retriever: DocumentRetriever
    matkul: str | None = None
    language: str | None = None
    suggested_questions: list[dict[str, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


class AppState:
    embedder: Embedder | None = None
    generator: TanyaPDFGenerator | None = None
    sample_docs: dict[str, DocEntry] = {}
    uploaded_docs: OrderedDict[str, DocEntry] = OrderedDict()
    lock: threading.Lock = threading.Lock()


state = AppState()


def extract_chunks_from_pdf(
    pdf_path: Path,
    doc_id: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_words: int = MIN_WORDS,
) -> tuple[list[dict[str, Any]], int, int]:
    """Ekstrak teks per halaman dengan PyMuPDF lalu pecah menjadi chunk sliding-window."""
    chunks: list[dict[str, Any]] = []
    skipped = 0
    step = max(1, chunk_size - overlap)

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        if total_pages > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Jumlah halaman ({total_pages}) melebihi batas maksimal ({MAX_PDF_PAGES} halaman).",
            )

        for page_idx, page in enumerate(doc, start=1):
            raw = page.get_text("text") or ""
            cleaned = re.sub(r"\s+", " ", raw).strip()
            words = cleaned.split()
            if len(words) < min_words:
                skipped += 1
                continue

            ci = 0
            start = 0
            while start < len(words):
                piece = words[start : start + chunk_size]
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}_p{page_idx:04d}_c{ci:02d}",
                        "doc_id": doc_id,
                        "halaman": page_idx,
                        "n_kata": len(piece),
                        "teks": " ".join(piece),
                    }
                )
                if start + chunk_size >= len(words):
                    break
                start += step
                ci += 1

    return chunks, total_pages, skipped


def encode_chunks(chunks: list[dict[str, Any]], embedder: Embedder, cache_path: Path | None = None) -> np.ndarray:
    """Hitung embedding chunk menggunakan Embedder yang sama dengan tahap evaluasi."""
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        return build_or_load_embeddings(chunks, embedder, cache_path)

    if hasattr(embedder, "encode_passages"):
        return embedder.encode_passages([c["teks"] for c in chunks], show_progress=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        return build_or_load_embeddings(chunks, embedder, Path(tmpdir) / "emb.npy")


def load_sample_documents() -> None:
    """Muat daftar PDF contoh bawaan dari data/samples/manifest.json (jika tersedia)."""
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists() or state.embedder is None:
        return

    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in items:
        pdf_path = SAMPLES_DIR / item["filename"]
        if not pdf_path.exists():
            print(f"[WARN] Sample PDF tidak ditemukan, dilewati: {pdf_path}")
            continue

        doc_id = item["doc_id"]
        chunks, total_pages, skipped = extract_chunks_from_pdf(pdf_path, doc_id)
        if not chunks:
            print(f"[WARN] Sample PDF tanpa teks terindeks, dilewati: {pdf_path}")
            continue

        cache_file = SAMPLE_CACHE_DIR / f"{doc_id}_cs{CHUNK_SIZE}.npy"
        embs = encode_chunks(chunks, state.embedder, cache_path=cache_file)
        retriever = DocumentRetriever(chunks, embs)

        state.sample_docs[doc_id] = DocEntry(
            doc_id=doc_id,
            title=item.get("title", pdf_path.stem),
            filename=item["filename"],
            is_sample=True,
            total_pages=total_pages,
            skipped_pages=skipped,
            total_chunks=len(chunks),
            file_path=pdf_path,
            chunks=chunks,
            embeddings=embs,
            retriever=retriever,
            matkul=item.get("matkul"),
            language=item.get("language"),
            suggested_questions=item.get("suggested_questions", []),
        )
        print(f"[INFO] Loaded sample '{doc_id}' ({total_pages} hal, {len(chunks)} chunks)")


def get_doc_entry(doc_id: str) -> DocEntry:
    if doc_id in state.sample_docs:
        return state.sample_docs[doc_id]
    with state.lock:
        if doc_id in state.uploaded_docs:
            state.uploaded_docs.move_to_end(doc_id)
            return state.uploaded_docs[doc_id]
    raise HTTPException(
        status_code=404,
        detail="Dokumen tidak ditemukan atau sesi sudah kedaluwarsa. Silakan unggah ulang PDF Anda.",
    )


def build_citations(entry: DocEntry, question: str, cited_pages: list[int]) -> list[dict[str, Any]]:
    """Ambil cuplikan teks chunk paling relevan untuk setiap halaman yang disitasi LLM."""
    if not cited_pages or state.embedder is None:
        return []

    q_vec = state.embedder.encode_queries([question], show_progress=False)[0]
    seen: set[int] = set()
    citations: list[dict[str, Any]] = []

    for page in cited_pages:
        if page in seen:
            continue
        seen.add(page)

        page_indices = [i for i, c in enumerate(entry.chunks) if c["halaman"] == page]
        if not page_indices:
            continue

        # Pilih chunk dengan kemiripan semantik tertinggi di halaman tersebut
        scores = entry.embeddings[page_indices] @ q_vec
        best_idx = page_indices[int(np.argmax(scores))]
        best_chunk = entry.chunks[best_idx]

        citations.append(
            {
                "page": page,
                "chunk_id": best_chunk["chunk_id"],
                "snippet": best_chunk["teks"],
            }
        )
    return citations


def serialize_doc(entry: DocEntry) -> dict[str, Any]:
    return {
        "doc_id": entry.doc_id,
        "title": entry.title,
        "filename": entry.filename,
        "is_sample": entry.is_sample,
        "matkul": entry.matkul,
        "language": entry.language,
        "total_pages": entry.total_pages,
        "skipped_pages": entry.skipped_pages,
        "total_chunks": entry.total_chunks,
        "suggested_questions": entry.suggested_questions,
        "file_url": f"/api/documents/{entry.doc_id}/file",
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[STARTUP] Memuat embedder: {EMBED_MODEL} ...")
    state.embedder = Embedder(EMBED_MODEL, device="cpu")

    if os.getenv("GEMINI_API_KEY"):
        state.generator = TanyaPDFGenerator(model_name=LLM_MODEL)
        print(f"[STARTUP] Generator siap: {LLM_MODEL}")
    else:
        print("[WARN] GEMINI_API_KEY belum diset. Endpoint /api/ask akan mengembalikan 503.")

    load_sample_documents()
    yield


app = FastAPI(
    title="TanyaPDF API",
    description="RESTful API Hybrid RAG (BM25 + multilingual-e5-small + Gemini) dengan sitasi halaman & penolakan OOS.",
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
allow_origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=(allow_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, description="ID dokumen dari /api/documents")
    question: str = Field(..., min_length=2, max_length=1000, description="Pertanyaan pengguna")
    top_k: int = Field(default=TOP_K, ge=1, le=10)


class CitationItem(BaseModel):
    page: int
    chunk_id: str
    snippet: str


class AskResponse(BaseModel):
    doc_id: str
    question: str
    dalam_cakupan: bool
    jawaban: str
    halaman_sumber: list[int]
    alasan_singkat: str
    citations: list[CitationItem]
    retrieved_pages: list[int]
    top1_dense_sim: float
    latency_s: float


@app.get("/")
def root():
    return {"service": "TanyaPDF API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embed_model": EMBED_MODEL,
        "llm_model": LLM_MODEL,
        "embedder_loaded": state.embedder is not None,
        "gemini_configured": state.generator is not None,
        "sample_docs_count": len(state.sample_docs),
        "uploaded_docs_count": len(state.uploaded_docs),
    }


@app.get("/api/documents")
def list_documents():
    samples = [serialize_doc(d) for d in state.sample_docs.values()]
    with state.lock:
        uploads = [serialize_doc(d) for d in state.uploaded_docs.values()]
    return {"samples": samples, "uploads": uploads}


@app.post("/api/documents", status_code=201)
def upload_document(file: UploadFile = File(...)):
    if state.embedder is None:
        raise HTTPException(status_code=503, detail="Model embedding belum siap.")

    filename = Path(file.filename or "dokumen.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Hanya file berformat .pdf yang didukung.")

    content = file.file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_PDF_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Ukuran file ({size_mb:.1f} MB) melebihi batas maksimal ({MAX_PDF_MB} MB).",
        )
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Isi file bukan dokumen PDF yang valid.")

    doc_id = f"up_{uuid.uuid4().hex[:10]}"
    saved_path = UPLOAD_DIR / f"{doc_id}.pdf"
    saved_path.write_bytes(content)

    try:
        chunks, total_pages, skipped = extract_chunks_from_pdf(saved_path, doc_id)
        if not chunks:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail="PDF tidak memiliki teks yang dapat dibaca (kemungkinan hasil scan gambar murni).",
            )

        with state.lock:
            embs = encode_chunks(chunks, state.embedder)

        retriever = DocumentRetriever(chunks, embs)
        entry = DocEntry(
            doc_id=doc_id,
            title=Path(filename).stem,
            filename=filename,
            is_sample=False,
            total_pages=total_pages,
            skipped_pages=skipped,
            total_chunks=len(chunks),
            file_path=saved_path,
            chunks=chunks,
            embeddings=embs,
            retriever=retriever,
        )

        with state.lock:
            state.uploaded_docs[doc_id] = entry
            while len(state.uploaded_docs) > MAX_UPLOADED_DOCS:
                _, evicted = state.uploaded_docs.popitem(last=False)
                evicted.file_path.unlink(missing_ok=True)

        return serialize_doc(entry)
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Gagal memproses PDF: {exc}") from exc


@app.post("/api/ask", response_model=AskResponse)
def ask_document(req: AskRequest):
    if state.embedder is None or state.generator is None:
        raise HTTPException(status_code=503, detail="Layanan AI belum siap (cek GEMINI_API_KEY).")

    entry = get_doc_entry(req.doc_id)
    question = req.question.strip()

    t0 = time.time()
    try:
        res = answer_question(
            entry.retriever,
            state.embedder,
            state.generator,
            question,
            top_k=req.top_k,
            method="hybrid",
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal menghasilkan jawaban dari LLM: {exc}") from exc

    dalam_cakupan = bool(res["dalam_cakupan"])
    halaman_sumber = res["halaman_sumber"] if dalam_cakupan else []
    citations = build_citations(entry, question, halaman_sumber) if dalam_cakupan else []
    latency_s = round(time.time() - t0, 2)

    return AskResponse(
        doc_id=req.doc_id,
        question=question,
        dalam_cakupan=dalam_cakupan,
        jawaban=res["jawaban"],
        halaman_sumber=halaman_sumber,
        alasan_singkat=res["alasan_singkat"],
        citations=[CitationItem(**c) for c in citations],
        retrieved_pages=res["retrieved_pages"],
        top1_dense_sim=float(res["top1_dense_sim"]),
        latency_s=latency_s,
    )


@app.get("/api/documents/{doc_id}/file")
def get_document_file(doc_id: str):
    entry = get_doc_entry(doc_id)
    if not entry.file_path.exists():
        raise HTTPException(status_code=404, detail="File PDF tidak lagi tersedia di server.")
    return FileResponse(
        path=entry.file_path,
        media_type="application/pdf",
        filename=entry.filename,
        content_disposition_type="inline",
    )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if doc_id in state.sample_docs:
        raise HTTPException(status_code=400, detail="Dokumen contoh bawaan tidak dapat dihapus.")
    with state.lock:
        entry = state.uploaded_docs.pop(doc_id, None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")
    entry.file_path.unlink(missing_ok=True)
    return {"deleted": True, "doc_id": doc_id}