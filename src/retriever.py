"""Retriever per-dokumen (BM25, Dense Multilingual + FAISS, dan Hybrid RRF) untuk TanyaPDF."""
import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

TOK_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    return TOK_RE.findall(text.lower())


def load_chunks(jsonl_path: str | Path) -> list[dict]:
    chunks = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def hash_chunks(chunks: list[dict]) -> str:
    """Sidik jari isi semua chunk (ID + teks). Berubah jika ukuran chunk/teks berubah, sehingga cache tidak basi."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["chunk_id"].encode("utf-8"))
        h.update(b"\0")
        h.update(c["teks"].encode("utf-8"))
        h.update(b"\1")
    return h.hexdigest()


class Embedder:
    """Wrapper SentenceTransformer yang otomatis menangani prefix model E5."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str = "cpu"):
        self.model_name = model_name
        self.is_e5 = "e5" in model_name.lower()
        self.model = SentenceTransformer(model_name, device=device)

    def encode_passages(self, texts: list[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        inputs = [f"passage: {t}" for t in texts] if self.is_e5 else texts
        vecs = self.model.encode(
            inputs,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, texts: list[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        inputs = [f"query: {t}" for t in texts] if self.is_e5 else texts
        vecs = self.model.encode(
            inputs,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)


def build_or_load_embeddings(
    chunks: list[dict],
    embedder: Embedder,
    cache_path: str | Path,
    batch_size: int = 32,
) -> np.ndarray:
    """Muat embedding dari cache jika model DAN isi teks chunk sama, atau hitung ulang dan simpan."""
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".meta.json")
    text_hash = hash_chunks(chunks)

    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model_name") == embedder.model_name and meta.get("text_hash") == text_hash:
            return np.load(cache_path)
        print("Cache embedding tidak cocok (model atau isi chunk berubah), dihitung ulang.")

    print(f"Menghitung embedding {len(chunks)} chunks dengan {embedder.model_name}...")
    vecs = embedder.encode_passages([c["teks"] for c in chunks], batch_size=batch_size, show_progress=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vecs)
    meta_path.write_text(
        json.dumps(
            {"model_name": embedder.model_name, "text_hash": text_hash, "n_chunks": len(chunks)},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return vecs


class DocumentRetriever:
    """Retriever untuk 1 dokumen PDF (bisa dipakai evaluasi batch maupun chat 1 PDF)."""

    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize_bm25(c["teks"]) for c in chunks])
        self.index = None
        if embeddings is not None and len(chunks) > 0:
            vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)

    def _bm25_order(self, scores: np.ndarray, k: int) -> list[int]:
        """Urutan chunk berdasarkan skor BM25. Chunk bernilai 0 (tak ada kata yang cocok) DIBUANG, bukan diurutkan acak."""
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in order if scores[i] > 0]

    def search_bm25(self, query: str, top_k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize_bm25(query))
        return [{**self.chunks[i], "score": float(scores[i])} for i in self._bm25_order(scores, top_k)]

    def search_dense(self, query_vec: np.ndarray, top_k: int = 5) -> list[dict]:
        if self.index is None:
            raise ValueError("Index dense belum dibuat untuk dokumen ini.")
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q, k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], indices[0]) if i >= 0]

    def search_hybrid(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int = 5,
        pool_k: int = 20,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Gabungkan BM25 + Dense memakai Reciprocal Rank Fusion (RRF)."""
        if self.index is None:
            raise ValueError("Index dense belum dibuat untuk dokumen ini.")
        n = len(self.chunks)
        k_pool = min(max(pool_k, top_k), n)

        bm25_scores = self.bm25.get_scores(tokenize_bm25(query))
        bm25_order = self._bm25_order(bm25_scores, k_pool)

        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        dense_scores, dense_indices = self.index.search(q, k_pool)
        dense_order = [int(i) for i in dense_indices[0] if i >= 0]
        dense_map = {int(i): float(s) for s, i in zip(dense_scores[0], dense_indices[0]) if i >= 0}

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_order, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(dense_order, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                **self.chunks[idx],
                "score": float(score),
                "dense_score": dense_map.get(idx, 0.0),
                "bm25_score": float(bm25_scores[idx]),
            }
            for idx, score in ranked
        ]