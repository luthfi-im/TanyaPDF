"""Verifikasi isi dataset Q&A TanyaPDF terhadap teks PDF aslinya (v2).

Yang diperiksa (hal yang TIDAK tertangkap prepare_dataset.py):
1. Halaman rujukan benar? Jawaban baris "Dalam" dicari di PDF; jika jendela halaman lain jauh lebih cocok
   daripada halaman yang tertulis, baris ditandai PERIKSA. Jika skor rendah tapi halaman rujukan tetap yang
   paling cocok (mis. PDF Inggris vs jawaban Indonesia), ditandai OK_LEMAH.
2. Pertanyaan "Luar" benar-benar tidak ada di PDF-nya? Hanya memakai kata khas (jarang muncul lintas-dokumen)
   dan menghasilkan tiga status: PERIKSA_SENDIRI, ADA_DI_PDF_LAIN, atau OK.
3. Hash SHA-256 tiap PDF (pdf_sha256_<versi>.csv) agar versi PDF yang dipakai tercatat.

Contoh:
  python scripts/verifikasi_dataset.py --qa data/processed/qa_v5_clean.csv \
      --docs data/processed/doc_split_v5.csv --pdf-dir data/pdf --out data/processed --versi v5
"""
import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

try:
    import pymupdf as fitz
except ImportError:
    import fitz

STOP = set("""yang dan atau dengan untuk pada dari dalam adalah akan oleh juga dapat tidak ada itu ini sebagai
karena sehingga setelah sebelum antara serta lebih jika maka saat ketika bagaimana apa apakah mengapa berapa
saja sebuah suatu para hanya telah sudah masih seperti yaitu yakni tersebut terhadap melalui menjadi
digunakan menggunakan dipakai memakai dilakukan membuat membantu memastikan menampilkan terlihat berarti
kasus model metode teknik sistem proses hasil bagian nilai jenis fungsi algoritma data informasi
harus sering biasanya selalu cukup jumlah daftar tabel kerja orang langsung selama sekitar keduanya
tahun sekarang tetapi pasti salah benar tinggi rendah besar kecil waktu bahasa indonesia inggris
the and for with that this from are was were which have has not but can will been into
document dokumen halaman pdf materi modul contoh buku slide""".split())

TOK = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")


def tokens(text):
    return {
        t for t in TOK.findall(text.lower())
        if (len(t) >= 4 or any(c.isdigit() for c in t)) and t not in STOP
    }


def parse_pages(h, n):
    h = str(h).strip()
    if h in ("", "-"):
        return []
    out = []
    for part in re.split(r"\s*,\s*", h):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2) or m.group(1))
            out += [p for p in range(a, b + 1) if 1 <= p <= n]
    return sorted(set(out))


def load_pdf(path):
    with fitz.open(path) as d:
        return [tokens(pg.get_text()) for pg in d]


def window_scores(A, pages, L):
    """Skor kecocokan token jawaban untuk tiap jendela halaman berurutan sepanjang L."""
    res = []
    for s in range(0, max(1, len(pages) - L + 1)):
        u = set().union(*pages[s:s + L]) if pages else set()
        res.append((len(A & u) / len(A), s + 1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--versi", default="v1")
    a = ap.parse_args()

    qa = pd.read_csv(a.qa, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    docs = pd.read_csv(a.docs, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    pdf_dir, out = Path(a.pdf_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pages, hashes, bahasa = {}, [], {}
    for _, d in docs.iterrows():
        p = pdf_dir / d["pdf"].replace("\\", "/")
        pages[d["doc_id"]] = load_pdf(p)
        bahasa[d["doc_id"]] = d["Bahasa_dokumen"]
        hashes.append({
            "doc_id": d["doc_id"],
            "pdf": d["pdf"],
            "n_halaman": len(pages[d["doc_id"]]),
            "halaman_tanpa_teks": sum(1 for t in pages[d["doc_id"]] if not t),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
    pd.DataFrame(hashes).to_csv(out / f"pdf_sha256_{a.versi}.csv", index=False, encoding="utf-8-sig")

    # Frekuensi token per dokumen (untuk membuang kata yang ada di hampir semua halaman)
    common = {}
    for did, pg in pages.items():
        c = Counter(t for s in pg for t in s)
        n = len(pg)
        common[did] = {t for t, k in c.items() if n >= 8 and k / n > 0.4}

    # Indeks kata kunci -> {doc: [halaman]} + document frequency lintas korpus
    index = defaultdict(lambda: defaultdict(list))
    for did, pg in pages.items():
        for i, s in enumerate(pg, 1):
            for t in s:
                index[t][did].append(i)

    # Kata khas: muncul di maksimal 25% dokumen (atau minimal 3 dokumen) di seluruh korpus
    max_df = max(3, int(len(pages) * 0.25))

    rows, offs = [], defaultdict(list)
    for _, r in qa.iterrows():
        did = r["doc_id"]
        pg = pages[did]
        n = len(pg)

        if r["Dalam/luar cakupan"] == "Dalam":
            cited = parse_pages(r["Halaman"], n)
            A = tokens(r["Jawaban acuan"]) - common[did]
            if not cited or len(A) < 4:
                rows.append((r["ID"], did, "Dalam", "LEWAT", "jawaban terlalu pendek atau halaman kosong"))
                continue
            if not any(pg):
                rows.append((r["ID"], did, "Dalam", "LEWAT", "PDF tanpa teks (kemungkinan hasil pindai)"))
                continue

            L = len(cited)
            cs = len(A & set().union(*[pg[p - 1] for p in cited])) / len(A)
            best, start = max(window_scores(A, pg, L))
            overlap = set(range(start, start + L)) & set(cited)

            if best >= cs + 0.15 and best >= 0.35 and not overlap:
                off = start - cited[0]
                offs[did].append(off)
                rows.append((
                    r["ID"], did, "Dalam", "PERIKSA",
                    f"rujukan hal. {r['Halaman']} cocok {cs:.2f}; hal. {start}"
                    f"{'-' + str(start + L - 1) if L > 1 else ''} cocok {best:.2f} (selisih {off:+d})"
                ))
            elif cs < 0.25:
                # Jika ada kecocokan dan tidak ada jendela lain yang jauh lebih baik -> OK_LEMAH
                if cs > 0 and best < cs + 0.15:
                    rows.append((
                        r["ID"], did, "Dalam", "OK_LEMAH",
                        f"cocok {cs:.2f} di hal. {r['Halaman']} (terbaik di dokumen; bahasa={bahasa[did]})"
                    ))
                else:
                    rows.append((
                        r["ID"], did, "Dalam", "PERIKSA",
                        f"jawaban kurang ditemukan di hal. {r['Halaman']} (cocok {cs:.2f})"
                    ))
            else:
                rows.append((r["ID"], did, "Dalam", "OK", f"cocok {cs:.2f}"))

        else:
            # Pemeriksaan Luar Cakupan: hanya pakai kata khas (panjang >= 5, bukan angka, jarang lintas PDF)
            kw = [
                t for t in tokens(r["Pertanyaan"])
                if len(t) >= 5 and not t.isdigit() and len(index.get(t, {})) <= max_df
            ]
            own = {
                t: index[t][did]
                for t in kw
                if index[t].get(did) and len(index[t][did]) <= max(3, n // 20)
            }
            other = defaultdict(set)
            for t in kw:
                for d2, ps in index[t].items():
                    if d2 != did and len(ps) <= max(3, len(pages[d2]) // 20):
                        other[d2].add(t)
            lain = {d2: sorted(ts) for d2, ts in other.items() if len(ts) >= 2}

            msg = []
            if own:
                msg.append(
                    "kata khas ada di PDF sendiri: "
                    + ", ".join(f"{t}(hal. {','.join(map(str, v[:3]))})" for t, v in own.items())
                )
            if lain:
                msg.append(
                    "topik mirip ada di: "
                    + "; ".join(f"{d2}[{', '.join(ts)}]" for d2, ts in lain.items())
                )

            if own:
                status = "PERIKSA_SENDIRI"
            elif lain:
                status = "ADA_DI_PDF_LAIN"
            else:
                status = "OK"

            rows.append((r["ID"], did, "Luar", status, " | ".join(msg) or "tidak ada kata khas yang cocok"))

    res = pd.DataFrame(rows, columns=["ID", "doc_id", "cakupan", "status", "detail"])
    res.to_csv(out / f"hasil_verifikasi_{a.versi}.csv", index=False, encoding="utf-8-sig")

    print("RINGKASAN")
    print(res.groupby(["cakupan", "status"]).size().to_string())
    print("\nPERGESERAN SERAGAM PER DOKUMEN (jika ada)")
    for did, o in offs.items():
        tot = (res[(res.doc_id == did) & (res.cakupan == "Dalam")].status != "LEWAT").sum()
        mode, _ = Counter(o).most_common(1)[0]
        k = sum(1 for x in o if abs(x - mode) <= 1)
        if len(o) >= 3 and len(o) / max(tot, 1) >= 0.4 and k / len(o) >= 0.6:
            print(
                f"  {did} ({bahasa[did]}): {len(o)}/{tot} baris bergeser, "
                f"modus {mode:+d} halaman -> kemungkinan nomor cetak vs nomor halaman PDF"
            )
    print(f"\nTemuan lengkap: {out / f'hasil_verifikasi_{a.versi}.csv'}")


if __name__ == "__main__":
    main()