"""Hitung pertanyaan 'Dalam' yang SEMUA halaman rujukannya tidak punya teks terindeks (mis. slide berupa gambar).

Pertanyaan seperti ini tidak mungkin ditemukan retriever teks. Aturannya seragam untuk semua baris
(bukan hanya yang gagal), jadi aman dipakai untuk melaporkan batas sistem.

Pakai:
  python scripts/cek_halaman_terindeks.py --qa data/processed/qa_v6_clean.csv --chunks data/processed/chunks_v6.jsonl --split latih
"""
import argparse
import json
import re

import pandas as pd


def parse_pages(h: str) -> set:
    out = set()
    for part in re.split(r"\s*,\s*", str(h).strip()):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2) or m.group(1))
            out.update(range(a, b + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", default="data/processed/qa_v6_clean.csv")
    ap.add_argument("--chunks", default="data/processed/chunks_v6.jsonl")
    ap.add_argument("--split", default="latih", choices=["latih", "uji", "semua"])
    a = ap.parse_args()

    qa = pd.read_csv(a.qa, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    qa = qa[qa["Dalam/luar cakupan"] == "Dalam"]
    if a.split != "semua":
        qa = qa[qa["Split"] == a.split]

    with open(a.chunks, encoding="utf-8") as f:
        indexed = {(c["doc_id"], c["halaman"]) for c in map(json.loads, filter(None, (l.strip() for l in f)))}

    qa = qa.assign(
        tidak_terindeks=[
            not any((r.doc_id, p) in indexed for p in parse_pages(r.Halaman)) for r in qa.itertuples()
        ]
    )
    bad = qa[qa["tidak_terindeks"]]
    print(f"Pertanyaan Dalam (split {a.split}): {len(qa)}")
    print(f"Halaman rujukan tidak terindeks   : {len(bad)} ({100 * len(bad) / max(len(qa), 1):.1f}%)")
    if len(bad):
        print(bad[["ID", "doc_id", "Halaman", "Pertanyaan"]].to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    main()