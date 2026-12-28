"""Pipeline RAG TanyaPDF: Hybrid Retriever + Gemini API (Structured Output & OOS Guard)."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retriever import DocumentRetriever, Embedder, build_or_load_embeddings, load_chunks

DEFAULT_MODEL = "gemini-3.5-flash-lite"

REFUSAL_ID = (
    "Maaf, informasi untuk menjawab pertanyaan tersebut tidak ditemukan "
    "dalam dokumen PDF yang diberikan."
)

SYSTEM_INSTRUCTION = """Kamu adalah asisten tanya-jawab dokumen akademik bernama TanyaPDF.

ATURAN KETAT (WAJIB DIPATUHI):
1. Jawab HANYA berdasarkan potongan konteks PDF yang diberikan di dalam tag <konteks>.
2. DILARANG KERAS memakai pengetahuan luar, asumsi pribadi, atau fakta umum yang tidak tertulis di <konteks>.
3. Jika pertanyaan menanyakan topik, angka, rumus, studi kasus, atau detail yang TIDAK ada di <konteks> (termasuk pertanyaan yang temanya mirip tetapi detail/kasusnya tidak dibahas di dokumen), kamu WAJIB menetapkan `dalam_cakupan = false`, mengosongkan `halaman_sumber = []`, dan menulis penolakan sopan bahwa informasi tidak tersedia di dokumen.
4. Gunakan bahasa yang sama dengan pertanyaan pengguna (Bahasa Indonesia jika ditanya dalam Bahasa Indonesia, Bahasa Inggris jika ditanya dalam Bahasa Inggris), meskipun teks <konteks> berbahasa lain.
5. Jika `dalam_cakupan = true`, tulis jawaban yang ringkas, langsung ke inti, akurat sesuai teks, dan cantumkan nomor halaman yang benar-benar dipakai pada `halaman_sumber`.
6. Jangan pernah mengarang nomor halaman di luar nomor yang tertera pada tag [Kutipan ... | Halaman X].
"""


class RAGResponse(BaseModel):
    dalam_cakupan: bool = Field(
        description="True jika pertanyaan dapat dijawab langsung dari <konteks>; False jika informasi tidak ada atau tidak cukup di <konteks>."
    )
    jawaban: str = Field(
        description="Jawaban ringkas dan akurat dalam bahasa pertanyaan berdasarkan <konteks>, atau penolakan sopan jika dalam_cakupan=False."
    )
    halaman_sumber: list[int] = Field(
        description="Daftar nomor halaman dari <konteks> yang digunakan untuk menjawab. Kosongkan ([]) jika dalam_cakupan=False."
    )
    alasan_singkat: str = Field(
        description="Penjelasan 1 kalimat singkat mengenai bukti di konteks atau alasan penolakan."
    )


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[Kutipan {i} | Halaman {c['halaman']}]\n{c['teks']}")
    return "\n\n".join(blocks)


class TanyaPDFGenerator:
    """Generator berbasis Gemini API dengan structured output dan retry otomatis."""

    def __init__(self, model_name: str = DEFAULT_MODEL, api_key: str | None = None, temperature: float = 0.0):
        load_dotenv()
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY belum diset. Tambahkan ke file .env atau environment variable.")
        self.client = genai.Client(api_key=key)
        self.model_name = model_name
        self.temperature = temperature

    def generate(
        self,
        question: str,
        retrieved_chunks: list[dict],
        max_retries: int = 4,
    ) -> dict:
        if not retrieved_chunks:
            return {
                "dalam_cakupan": False,
                "jawaban": REFUSAL_ID,
                "halaman_sumber": [],
                "alasan_singkat": "Tidak ada potongan teks yang berhasil diambil dari dokumen.",
            }

        context_str = format_context(retrieved_chunks)
        prompt = (
            f"<konteks>\n{context_str}\n</konteks>\n\n"
            f"Pertanyaan pengguna:\n{question}"
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=RAGResponse,
        )

        last_err = None
        for attempt in range(max_retries):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                parsed = resp.parsed
                if parsed is None:
                    parsed = RAGResponse.model_validate_json(resp.text)
                return self._sanitize(parsed, retrieved_chunks)
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                is_transient = any(k in msg for k in ("429", "resource_exhausted", "quota", "503", "unavailable", "timeout"))
                if is_transient and attempt < max_retries - 1:
                    wait = min(60, (2 ** attempt) * 4)
                    print(f"  [Retry {attempt + 1}/{max_retries}] Rate limit/gangguan sementara, tunggu {wait} detik...")
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError(f"Gagal memanggil Gemini API setelah {max_retries} percobaan: {last_err}")

    @staticmethod
    def _sanitize(parsed: RAGResponse, retrieved_chunks: list[dict]) -> dict:
        """Pastikan nomor halaman sitasi hanya berasal dari chunk yang benar-benar diberikan."""
        valid_pages = {int(c["halaman"]) for c in retrieved_chunks}
        pages = sorted({int(p) for p in parsed.halaman_sumber if int(p) in valid_pages})

        if not parsed.dalam_cakupan:
            return {
                "dalam_cakupan": False,
                "jawaban": parsed.jawaban.strip() or REFUSAL_ID,
                "halaman_sumber": [],
                "alasan_singkat": parsed.alasan_singkat.strip(),
            }
        return {
            "dalam_cakupan": True,
            "jawaban": parsed.jawaban.strip(),
            "halaman_sumber": pages,
            "alasan_singkat": parsed.alasan_singkat.strip(),
        }


def answer_question(
    retriever: DocumentRetriever,
    embedder: Embedder,
    generator: TanyaPDFGenerator,
    question: str,
    top_k: int = 5,
    method: str = "hybrid",
) -> dict:
    """Pipeline lengkap 1 pertanyaan: retrieve -> generate."""
    q_vec = embedder.encode_queries([question], show_progress=False)[0]
    if method == "bm25":
        chunks = retriever.search_bm25(question, top_k=top_k)
    elif method == "dense":
        chunks = retriever.search_dense(q_vec, top_k=top_k)
    else:
        chunks = retriever.search_hybrid(question, q_vec, top_k=top_k)

    # Catat juga skor dense top-1 untuk bahan analisis/logging
    dense_top1 = retriever.search_dense(q_vec, top_k=1)
    top1_dense_sim = dense_top1[0]["score"] if dense_top1 else 0.0

    result = generator.generate(question, chunks)
    result["retrieved_pages"] = [c["halaman"] for c in chunks]
    result["top1_dense_sim"] = round(float(top1_dense_sim), 4)
    return result


def main():
    """Uji cepat 1 pertanyaan ke 1 doc_id langsung dari terminal."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--doc-id", required=True, help="Contoh: NLP_05, DM_01, PW_01")
    ap.add_argument("--tanya", required=True, help="Pertanyaan uji")
    ap.add_argument("--chunks", default="data/processed/chunks_v6.jsonl")
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--llm-model", default=DEFAULT_MODEL)
    ap.add_argument("--cache-dir", default="data/index")
    ap.add_argument("--top-k", type=int, default=5)
    a = ap.parse_args()

    all_chunks = load_chunks(a.chunks)
    embedder = Embedder(a.embed_model, device="cpu")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", a.embed_model)
    cache = Path(a.cache_dir) / f"{slug}_{Path(a.chunks).stem}.npy"
    emb_all = build_or_load_embeddings(all_chunks, embedder, cache)

    idxs = [i for i, c in enumerate(all_chunks) if c["doc_id"] == a.doc_id]
    if not idxs:
        raise SystemExit(f"doc_id '{a.doc_id}' tidak ditemukan di {a.chunks}")

    retriever = DocumentRetriever([all_chunks[i] for i in idxs], emb_all[idxs])
    generator = TanyaPDFGenerator(model_name=a.llm_model)

    out = answer_question(retriever, embedder, generator, a.tanya, top_k=a.top_k, method="hybrid")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()