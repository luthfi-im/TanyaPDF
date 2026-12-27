"""Ekstraksi teks per halaman dan chunking PDF untuk TanyaPDF (Tahap 1).

Mode batch (semua PDF dari doc_split_v6.csv):
  python src/ingest.py --docs data/processed/doc_split_v6.csv --pdf-dir data/pdf \
      --out data/processed/chunks_v6.jsonl --chunk-size 400 --overlap 60

Fungsi `extract_pdf_chunks` juga bisa langsung di-import untuk memproses 1 PDF unggahan pengguna.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

import pandas as pd

try:
    import pymupdf as fitz
except ImportError:
    import fitz


def clean_text(text: str) -> str:
    """Bersihkan karakter kontrol, spasi berlebih, dan potongan kata di akhir baris PDF."""
    if not text:
        return ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Gabungkan kata yang terpotong tanda hubung di pergantian baris (umum di PDF buku)
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def chunk_words(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    """Pecah teks menjadi potongan kata dengan overlap tetap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size harus > 0")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap harus di antara 0 dan chunk_size - 1")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


def extract_pdf_chunks(
    pdf_path: Path,
    doc_id: str,
    pdf_rel: str = "",
    matkul: str = "",
    bahasa: str = "",
    split: str = "",
    chunk_size: int = 400,
    overlap: int = 60,
    min_words: int = 5,
) -> tuple[list[dict], dict]:
    """Ekstrak satu PDF menjadi daftar chunk bermetadata halaman fisik (1-indexed)."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"File PDF tidak ditemukan: {pdf_path}")

    rel = pdf_rel.replace("\\", "/") if pdf_rel else pdf_path.name
    records = []
    skipped_pages = []

    with fitz.open(pdf_path) as doc:
        n_pages = len(doc)
        for page_num, page in enumerate(doc, start=1):
            cleaned = clean_text(page.get_text())
            parts = chunk_words(cleaned, chunk_size=chunk_size, overlap=overlap)
            # Lewati halaman kosong atau terlalu pendek (mis. hanya nomor halaman / gambar murni)
            if not parts or len(cleaned.split()) < min_words:
                skipped_pages.append(page_num)
                continue

            for idx, part in enumerate(parts):
                records.append({
                    "chunk_id": f"{doc_id}_p{page_num:04d}_c{idx:02d}",
                    "doc_id": doc_id,
                    "pdf": rel,
                    "matkul": matkul,
                    "bahasa": bahasa,
                    "split": split,
                    "halaman": page_num,
                    "chunk_idx": idx,
                    "n_kata": len(part.split()),
                    "teks": part,
                })

    stats = {
        "doc_id": doc_id,
        "pdf": rel,
        "n_halaman": n_pages,
        "n_dilewati": len(skipped_pages),
        "n_chunks": len(records),
    }
    return records, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", default="data/processed/doc_split_v6.csv")
    ap.add_argument("--pdf-dir", default="data/pdf")
    ap.add_argument("--out", default="data/processed/chunks_v6.jsonl")
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=60)
    ap.add_argument("--min-words", type=int, default=5)
    a = ap.parse_args()

    if a.chunk_size <= 0 or not (0 <= a.overlap < a.chunk_size):
        raise SystemExit("Parameter tidak valid: pastikan chunk_size > 0 dan 0 <= overlap < chunk_size.")

    docs = pd.read_csv(a.docs, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    pdf_dir = Path(a.pdf_dir)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    doc_stats = []
    for _, d in docs.iterrows():
        pdf_path = pdf_dir / d["pdf"].replace("\\", "/")
        chunks, stats = extract_pdf_chunks(
            pdf_path=pdf_path,
            doc_id=d["doc_id"],
            pdf_rel=d["pdf"],
            matkul=d.get("Matkul", ""),
            bahasa=d.get("Bahasa_dokumen", ""),
            split=d.get("Split", ""),
            chunk_size=a.chunk_size,
            overlap=a.overlap,
            min_words=a.min_words,
        )
        all_chunks.extend(chunks)
        doc_stats.append(stats)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in all_chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    word_counts = [c["n_kata"] for c in all_chunks]
    total_pages = sum(s["n_halaman"] for s in doc_stats)
    total_skipped = sum(s["n_dilewati"] for s in doc_stats)

    print("RINGKASAN INGEST")
    print(f"  Output            : {out_path}")
    print(f"  Total PDF         : {len(doc_stats)}")
    print(f"  Total halaman     : {total_pages} (dilewati/kosong: {total_skipped})")
    print(f"  Total chunks      : {len(all_chunks)}")
    if word_counts:
        print(
            f"  Kata per chunk    : min={min(word_counts)}, "
            f"median={statistics.median(word_counts):.1f}, "
            f"mean={statistics.mean(word_counts):.1f}, "
            f"max={max(word_counts)}"
        )

    flagged = [s for s in doc_stats if s["n_chunks"] == 0 or s["n_dilewati"] / max(s["n_halaman"], 1) >= 0.1]
    if flagged:
        print("\nPDF dengan halaman kosong/pendek >= 10% (cek kemungkinan slide/hasil pindai):")
        for s in sorted(flagged, key=lambda x: x["n_dilewati"] / max(x["n_halaman"], 1), reverse=True):
            pct = 100 * s["n_dilewati"] / max(s["n_halaman"], 1)
            print(f"  {s['doc_id']:7s} | hal={s['n_halaman']:3d} | dilewati={s['n_dilewati']:3d} ({pct:4.1f}%) | chunks={s['n_chunks']:3d} | {s['pdf']}")

    if all_chunks:
        sample = all_chunks[0]
        print("\nContoh 1 chunk:")
        print(f"  {sample['chunk_id']} | hal={sample['halaman']} | n_kata={sample['n_kata']} | {sample['teks'][:120]}...")


if __name__ == "__main__":
    main()