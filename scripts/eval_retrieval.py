"""Evaluasi perbandingan retrieval (BM25 vs Dense vs Hybrid RRF) pada dataset TanyaPDF."""
import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retriever import DocumentRetriever, Embedder, build_or_load_embeddings, load_chunks


def parse_pages(h: str) -> set[int]:
    h = str(h).strip()
    if h in ("", "-"):
        return set()
    out = set()
    for part in re.split(r"\s*,\s*", h):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if m:
            a, b = int(m.group(1)), int(m.group(2) or m.group(1))
            out.update(range(a, b + 1))
    return out


def score_pages(retrieved: list[dict], targets: set[int]) -> dict:
    pages = [r["halaman"] for r in retrieved]
    mrr = 0.0
    for rank, p in enumerate(pages[:5], start=1):
        if p in targets:
            mrr = 1.0 / rank
            break
    return {
        "R@1": 1.0 if (set(pages[:1]) & targets) else 0.0,
        "R@3": 1.0 if (set(pages[:3]) & targets) else 0.0,
        "R@5": 1.0 if (set(pages[:5]) & targets) else 0.0,
        "MRR@5": mrr,
    }


def sha256_file(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qa", default="data/processed/qa_v6_clean.csv")
    ap.add_argument("--chunks", default="data/processed/chunks_v6.jsonl")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--split", default="latih", choices=["latih", "uji", "semua"])
    ap.add_argument("--final", action="store_true",
                    help="WAJIB untuk split uji/semua. Pakai SEKALI saja, setelah konfigurasi final dikunci.")
    ap.add_argument("--cache-dir", default="data/index")
    ap.add_argument("--out", default=None, help="default: data/processed/eval_retrieval_<split>.csv")
    a = ap.parse_args()

    if a.split != "latih" and not a.final:
        raise SystemExit("Split uji/semua DIKUNCI. Tambahkan --final hanya saat evaluasi akhir (sekali saja).")
    out_csv = Path(a.out or f"data/processed/eval_retrieval_{a.split}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    qa = pd.read_csv(a.qa, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if a.split != "semua":
        qa = qa[qa["Split"] == a.split].copy()

    chunks = load_chunks(a.chunks)
    embedder = Embedder(a.model, device="cpu")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", a.model)
    cache = Path(a.cache_dir) / f"{slug}_{Path(a.chunks).stem}.npy"
    emb_all = build_or_load_embeddings(chunks, embedder, cache)

    # Kelompokkan chunk & embedding per doc_id
    by_doc_idx = defaultdict(list)
    for i, c in enumerate(chunks):
        by_doc_idx[c["doc_id"]].append(i)

    retrievers = {
        did: DocumentRetriever([chunks[i] for i in idxs], emb_all[idxs])
        for did, idxs in by_doc_idx.items()
    }

    # Encode semua pertanyaan sekaligus (cepat di CPU)
    q_vecs = embedder.encode_queries(qa["Pertanyaan"].tolist(), show_progress=False)

    records = []
    tanpa_chunk = set()
    for (_, r), qv in zip(qa.iterrows(), q_vecs):
        if r["doc_id"] not in retrievers:
            tanpa_chunk.add(r["doc_id"])
            continue
        ret = retrievers[r["doc_id"]]
        targets = parse_pages(r["Halaman"])
        is_dalam = r["Dalam/luar cakupan"] == "Dalam"

        res_bm25 = ret.search_bm25(r["Pertanyaan"], top_k=5)
        res_dense = ret.search_dense(qv, top_k=5)
        res_hybrid = ret.search_hybrid(r["Pertanyaan"], qv, top_k=5)

        for method, res in [("bm25", res_bm25), ("dense", res_dense), ("hybrid", res_hybrid)]:
            m = score_pages(res, targets) if (is_dalam and targets) else {"R@1": np.nan, "R@3": np.nan, "R@5": np.nan, "MRR@5": np.nan}
            top1_score = res[0]["score"] if res else 0.0
            top1_dense = res[0].get("dense_score", res[0]["score"]) if (res and method != "bm25") else np.nan
            records.append({
                "ID": r["ID"],
                "doc_id": r["doc_id"],
                "Matkul": r["Matkul"],
                "Bahasa_dokumen": r["Bahasa_dokumen"],
                "cakupan": r["Dalam/luar cakupan"],
                "method": method,
                "top1_score": top1_score,
                "top1_dense_sim": top1_dense,
                "top5_pages": ",".join(str(x["halaman"]) for x in res),
                **m,
            })
    if tanpa_chunk:
        print("PERINGATAN: tidak ada chunk untuk dokumen:", sorted(tanpa_chunk), "(baris dilewati)")

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Catatan konfigurasi supaya hasil bisa dipertanggungjawabkan dan diulang
    config = {
        "split": a.split, "final": a.final, "model": a.model,
        "qa": a.qa, "sha256_qa": sha256_file(a.qa),
        "chunks": a.chunks, "sha256_chunks": sha256_file(a.chunks), "n_chunks": len(chunks),
        "n_pertanyaan": int(len(qa)), "n_dalam": int((qa["Dalam/luar cakupan"] == "Dalam").sum()),
    }
    out_csv.with_suffix(".config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    dalam = df[df["cakupan"] == "Dalam"]
    print(f"\n=== HASIL RETRIEVAL (Split: {a.split} | Model: {a.model}) ===")
    print("\n1. Keseluruhan (baris Dalam):")
    print(dalam.groupby("method")[["R@1", "R@3", "R@5", "MRR@5"]].mean().round(4).to_string())

    print("\n2. Per Bahasa Dokumen (Indonesia vs Inggris):")
    print(dalam.groupby(["Bahasa_dokumen", "method"])[["R@1", "R@3", "R@5", "MRR@5"]].mean().round(4).to_string())

    print("\n3. Per Mata Kuliah:")
    print(dalam.groupby(["Matkul", "method"])[["R@1", "R@3", "R@5", "MRR@5"]].mean().round(4).to_string())

    print("\n4. Sebaran Skor Top-1 Dense Cosine (Dalam vs Luar -> bahan threshold OOS):")
    dense_df = df[df["method"] == "dense"]
    print(dense_df.groupby("cakupan")["top1_score"].describe()[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(4).to_string())
    print(f"\nDetail tersimpan di: {out_csv}")


if __name__ == "__main__":
    main()