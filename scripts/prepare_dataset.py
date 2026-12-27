"""Bersihkan dataset Q&A TanyaPDF, cocokkan dengan berkas PDF, dan buat split per PDF/grup.

Input : CSV gabungan dari Google Sheets (kolom: ID, File, Halaman, Pertanyaan, Jawaban acuan,
        Bahasa pertanyaan, Jenis, Dalam/luar cakupan, Split)
Output (di folder --out):
  qa_<versi>_clean.csv          data Q&A bersih (satu baris per pertanyaan)
  doc_split_<versi>.csv         tabel PDF + unit split + split (latih/uji)
  perlu_diperbaiki_<versi>.csv  baris bermasalah yang harus diperbaiki manusia
  split_manifest_<versi>.json   catatan reproduksi (seed, jumlah, checksum, versi)

Contoh:
  python scripts/prepare_dataset.py data/raw/tanyapdf_gabungan.csv --out data/processed --versi v3 \\
      --pdf-dir data/pdf --grup "estimasi,prediksi,regresi" --oos-ke-penolakan

Opsi:
  --pdf-dir DIR         cocokkan kolom File dengan berkas PDF di DIR (termasuk subfolder), cek halaman <= jumlah halaman PDF
  --grup "a,b,c"        PDF yang topiknya berdekatan dijadikan SATU unit split (boleh dipakai berkali-kali)
  --oos-ke-penolakan    ganti jawaban acuan luar cakupan yang berisi jawaban panjang menjadi "Tidak ada di dokumen."
                        (jawaban aslinya disimpan di kolom Jawaban_umum)
"""
import argparse
import difflib
import hashlib
import json
import platform
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

SEED = 42
N_TEST_PER_MATKUL = 2  # unit uji per mata kuliah (3 x 2 = 6 unit uji, sisanya latih/tuning)
JENIS_OK = {"fakta", "definisi", "langkah", "alasan", "perbandingan", "luar cakupan"}
JENIS_ALIAS = {"diluar cakupan": "luar cakupan", "di luar cakupan": "luar cakupan"}
CAKUPAN_MAP = {"dalam": "Dalam", "dalam cakupan": "Dalam", "luar": "Luar", "luar cakupan": "Luar",
               "diluar cakupan": "Luar", "di luar cakupan": "Luar"}
MATKUL = {"NLP": "NLP", "PW": "Pemrograman Web", "DM": "Data Mining"}
PENOLAKAN = "Tidak ada di dokumen."
# Potongan catatan yang berarti baris HARUS diperbaiki manusia (catatan berawalan "info:" tidak dihitung)
PERLU_PERBAIKI = ("terpotong", "komentar penulis", "tidak dikenal", "pertanyaan sama", "ganda", "tidak terbaca",
                  "luar cakupan tapi", "jawaban bukan", "dalam cakupan tapi", "tidak konsisten", "melebihi", "PDF tidak ditemukan")


def clean_text(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"\.pdf$", "", s.strip())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def fix_autofill_names(df: pd.DataFrame, notes: dict) -> pd.DataFrame:
    """Nama file sama tapi berakhiran angka berurutan (3,4,5,...) = artefak seret-isi Google Sheets."""
    names = df["File"].unique()
    base = {n: re.sub(r"\s+\d+$", "", n) for n in names}
    counts = df.groupby("File").size()
    for b in set(base.values()):
        variants = [n for n in names if base[n] == b and n != b]
        if len(variants) >= 3 and all(counts[v] <= 2 for v in variants):
            for v in variants:
                df.loc[df["File"] == v, "File"] = b
            notes["nama_file_diperbaiki"] = f"{len(variants)} varian '{b} <angka>' digabung jadi '{b}'"
    return df


def norm_halaman(raw: str):
    """Halaman baku = nomor halaman PDF (angka pertama), format '3,5,11-12'. Kembalikan (baku, diubah?, ok?)."""
    s = clean_text(raw)
    if s == "-":
        return "-", False, True
    t = re.sub(r"\([^)]*\)", "", s)                 # buang nomor halaman buku dalam kurung
    t = re.sub(r"^Prak\.\s*\d+\s*,\s*", "", t, flags=re.I)  # "Prak. 5, 4-5" -> "4-5"
    t = t.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\s*(dan|&|;)\s*", ",", t)
    t = re.sub(r"\s*,\s*", ",", t).strip(" ,")
    ok = bool(re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", t))
    return (t if ok else s), t != s, ok


def max_page(h: str) -> int:
    nums = [int(x) for x in re.findall(r"\d+", h)] if h not in ("", "-") else []
    return max(nums) if nums else 0


def match_pdfs(files: list, pdfs: list) -> dict:
    """Cocokkan nama File di sheet dengan berkas PDF. Penugasan serakah: skor tertinggi dulu, tiap PDF sekali."""
    pairs = []
    for f in files:
        nf = norm_name(f)
        for p in pdfs:
            n = norm_name(p.stem)
            score = 1.0 if n == nf else 0.95 if (nf in n or n in nf) else difflib.SequenceMatcher(None, nf, n).ratio()
            pairs.append((score, f, p))
    result, used = {}, set()
    for score, f, p in sorted(pairs, key=lambda x: -x[0]):
        if score >= 0.85 and f not in result and p not in used:
            result[f] = p
            used.add(p)
    return result


def build_clean(df: pd.DataFrame, oos_ke_penolakan: bool = False):
    notes = {}
    for c in df.columns:
        if c != "Split":
            df[c] = df[c].map(clean_text)
    df["Catatan"] = ""
    df["Jawaban_umum"] = ""

    # ID: "DM_108" -> "DM-108"
    underscore = df["ID"].str.contains(r"^[A-Za-z]+_\d+$")
    if underscore.any():
        notes["id_diseragamkan"] = f"{int(underscore.sum())} ID memakai garis bawah, diganti tanda hubung"
        df["ID"] = df["ID"].str.replace("_", "-", regex=False)
    assert not df["ID"].duplicated().any(), f"ID dobel: {df.loc[df['ID'].duplicated(), 'ID'].tolist()}"

    df = fix_autofill_names(df, notes)
    df["Bahasa pertanyaan"] = df["Bahasa pertanyaan"].str.capitalize()

    # Dalam/luar cakupan dan Jenis: satu kosakata baku
    df["Dalam/luar cakupan"] = df["Dalam/luar cakupan"].str.lower().map(CAKUPAN_MAP).fillna("?")
    df.loc[df["Dalam/luar cakupan"] == "?", "Catatan"] += "label dalam/luar tidak dikenal; "
    ganda = df["Jenis"].str.contains(r"\+")
    df.loc[ganda, "Catatan"] += "label jenis ganda (diambil yang pertama); "
    df["Jenis"] = df["Jenis"].str.lower().str.split(r"\s*\+\s*").str[0].str.strip().replace(JENIS_ALIAS)
    df.loc[~df["Jenis"].isin(JENIS_OK), "Catatan"] += "label jenis tidak dikenal; "
    beda = (df["Jenis"] == "luar cakupan") != (df["Dalam/luar cakupan"] == "Luar")
    df.loc[beda, "Catatan"] += "label luar cakupan tidak konsisten (kolom Jenis vs Dalam/luar); "

    # Halaman
    res = df["Halaman"].map(norm_halaman)
    df["Halaman_asli"] = df["Halaman"]
    df["Halaman"] = res.str[0]
    df.loc[res.str[1], "Catatan"] += "info: halaman diseragamkan; "
    df.loc[~res.str[2], "Catatan"] += "format halaman tidak terbaca; "
    df.loc[df["Halaman"] == df["Halaman_asli"], "Halaman_asli"] = ""

    # Luar cakupan: harus berupa penolakan
    luar = df["Dalam/luar cakupan"] == "Luar"
    bukan_tolak = luar & ~df["Jawaban acuan"].str.lower().str.startswith("tidak ada")
    if oos_ke_penolakan and bukan_tolak.any():
        df.loc[bukan_tolak, "Jawaban_umum"] = df.loc[bukan_tolak, "Jawaban acuan"]
        df.loc[bukan_tolak, "Jawaban acuan"] = PENOLAKAN
        df.loc[bukan_tolak, "Catatan"] += "info: jawaban luar cakupan diganti penolakan (asli di Jawaban_umum; pastikan topik memang tidak ada di PDF); "
        notes["oos_diganti_penolakan"] = int(bukan_tolak.sum())
    else:
        df.loc[bukan_tolak, "Catatan"] += "luar cakupan: jawaban bukan 'Tidak ada di dokumen'; "
    df.loc[luar & (df["Halaman"] != "-"), "Catatan"] += "luar cakupan tapi halaman bukan '-'; "
    df.loc[~luar & df["Jawaban acuan"].str.lower().str.startswith("tidak ada di dokumen"), "Catatan"] += "dalam cakupan tapi jawaban 'Tidak ada'; "

    # Teks terpotong dan komentar penulis
    akhir = r"[?!.…)\"”']\s*$"
    df.loc[~df["Pertanyaan"].str.contains(akhir), "Catatan"] += "pertanyaan mungkin terpotong; "
    df.loc[~df["Jawaban acuan"].str.contains(akhir), "Catatan"] += "jawaban mungkin terpotong; "
    df.loc[df["Jawaban acuan"].str.contains(r"dari saya|menurut saya|penjelasan tambahan", case=False), "Catatan"] += "komentar penulis di jawaban acuan (hapus); "

    # Duplikat pertanyaan
    key = df["Pertanyaan"].str.lower()
    first = key.map(df.groupby(key)["ID"].first())
    dup = key.duplicated()
    df.loc[dup, "Catatan"] += "pertanyaan sama dengan " + first[dup] + "; "

    # Matkul dan dokumen
    df["Matkul_kode"] = df["ID"].str.extract(r"^([A-Za-z]+)")[0].str.upper()
    docs = []
    for kode in ["NLP", "PW", "DM"]:
        names = list(dict.fromkeys(df.loc[df["Matkul_kode"] == kode, "File"]))
        if kode == "NLP":
            names.sort(key=lambda n: int(re.match(r"(\d+)_", n).group(1)) if re.match(r"(\d+)_", n) else 99)
        for i, n in enumerate(names, 1):
            lang = "Inggris" if n.endswith("_en") else "Indonesia"
            docs.append({"doc_id": f"{kode}_{i:02d}", "File": n, "Matkul": MATKUL[kode], "Matkul_kode": kode, "Bahasa_dokumen": lang})
    doc = pd.DataFrame(docs)
    df = df.merge(doc[["File", "doc_id"]], on="File", how="left")
    df["Matkul"] = df["Matkul_kode"].map(MATKUL)
    df["Bahasa_dokumen"] = df["File"].map(doc.set_index("File")["Bahasa_dokumen"])
    return df, doc, notes


def attach_pdfs(df: pd.DataFrame, doc: pd.DataFrame, pdf_dir: Path, notes: dict):
    """Cocokkan File dengan berkas PDF, isi jumlah halaman, dan periksa halaman yang dirujuk."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    pdfs = sorted(pdf_dir.rglob("*.pdf"))
    m = match_pdfs(list(doc["File"]), pdfs)
    doc["pdf"] = doc["File"].map(lambda f: str(m[f].relative_to(pdf_dir)) if f in m else "")
    def n_pages(f):
        if f not in m:
            return 0
        with fitz.open(m[f]) as d:
            return len(d)
    doc["n_halaman_pdf"] = doc["File"].map(n_pages)
    tanpa_pdf = doc.loc[doc["pdf"] == "", "File"].tolist()
    pdf_tanpa_qa = [str(p.relative_to(pdf_dir)) for p in pdfs if p not in set(m.values())]
    notes["file_tanpa_pdf"] = tanpa_pdf
    notes["pdf_tanpa_qa"] = pdf_tanpa_qa
    pages = df["File"].map(doc.set_index("File")["n_halaman_pdf"])
    lewat = df["Halaman"].map(max_page) > pages
    df.loc[pages == 0, "Catatan"] += "PDF tidak ditemukan di folder; "
    df.loc[lewat & (pages > 0), "Catatan"] += "halaman melebihi jumlah halaman PDF; "
    return df, doc


def assign_units(doc: pd.DataFrame, grup: list, notes: dict) -> pd.DataFrame:
    """Unit split = satu PDF, atau satu grup PDF yang topiknya berdekatan."""
    doc = doc.copy()
    doc["unit_id"] = doc["doc_id"]
    for i, g in enumerate(grup, 1):
        want = {norm_name(x) for x in g.split(",") if x.strip()}
        hit = doc[doc["File"].map(norm_name).isin(want)]
        missing = want - set(hit["File"].map(norm_name))
        if missing:
            notes.setdefault("grup_tidak_ketemu", []).extend(sorted(missing))
        if len(hit):
            doc.loc[hit.index, "unit_id"] = f"{hit['Matkul_kode'].iloc[0]}_G{i}"
    return doc


def make_split(doc: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Split per unit: 2 unit uji per mata kuliah. Untuk NLP: 1 unit Inggris + 1 unit Indonesia."""
    doc = doc.copy()
    doc["Split"] = "latih"
    for kode, g in doc.groupby("Matkul_kode"):
        units = g.groupby("unit_id")["Bahasa_dokumen"].first()
        rng = random.Random(f"{seed}-{kode}")
        if kode == "NLP" and {"Inggris", "Indonesia"} <= set(units):
            pick = [rng.choice(sorted(units[units == b].index)) for b in ("Inggris", "Indonesia")]
        else:
            pick = rng.sample(sorted(units.index), N_TEST_PER_MATKUL)
        doc.loc[doc["unit_id"].isin(pick), "Split"] = "uji"
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default=".")
    ap.add_argument("--versi", default="v1")
    ap.add_argument("--pdf-dir", default=None)
    ap.add_argument("--grup", action="append", default=[])
    ap.add_argument("--oos-ke-penolakan", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v = args.versi

    raw = pd.read_csv(args.csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df, doc, notes = build_clean(raw, args.oos_ke_penolakan)
    if args.pdf_dir:
        df, doc = attach_pdfs(df, doc, Path(args.pdf_dir), notes)
    doc = assign_units(doc, args.grup, notes)
    doc = make_split(doc)
    df["Split"] = df["doc_id"].map(doc.set_index("doc_id")["Split"])
    df["unit_id"] = df["doc_id"].map(doc.set_index("doc_id")["unit_id"])

    # Pemeriksaan wajib
    assert df["doc_id"].notna().all(), "Ada baris tanpa dokumen"
    assert df.groupby("unit_id")["Split"].nunique().max() == 1, "LEAK: satu unit berada di dua split"
    assert (doc.groupby("Matkul_kode").apply(lambda g: g.loc[g["Split"] == "uji", "unit_id"].nunique()) == N_TEST_PER_MATKUL).all()

    luar = df["Dalam/luar cakupan"] == "Luar"
    doc["n_qa"] = doc["doc_id"].map(df.groupby("doc_id").size())
    doc["n_luar_cakupan"] = doc["doc_id"].map(df[luar].groupby("doc_id").size()).fillna(0).astype(int)

    cols = ["ID", "doc_id", "unit_id", "File", "Matkul", "Bahasa_dokumen", "Halaman", "Halaman_asli", "Pertanyaan",
            "Jawaban acuan", "Jawaban_umum", "Bahasa pertanyaan", "Jenis", "Dalam/luar cakupan", "Split", "Catatan"]
    clean_path = out / f"qa_{v}_clean.csv"
    df[cols].to_csv(clean_path, index=False, encoding="utf-8-sig")
    dcols = ["doc_id", "unit_id", "File"] + (["pdf", "n_halaman_pdf"] if args.pdf_dir else []) + \
            ["Matkul", "Bahasa_dokumen", "Split", "n_qa", "n_luar_cakupan"]
    doc[dcols].to_csv(out / f"doc_split_{v}.csv", index=False, encoding="utf-8-sig")

    def perlu_fix(c):
        parts = [p.strip() for p in c.split(";") if p.strip() and not p.strip().startswith("info:")]
        return any(k in p for p in parts for k in PERLU_PERBAIKI)
    perlu = df[df["Catatan"].map(perlu_fix)]
    perlu[["ID", "doc_id", "File", "Pertanyaan", "Jawaban acuan", "Halaman", "Catatan"]].to_csv(
        out / f"perlu_diperbaiki_{v}.csv", index=False, encoding="utf-8-sig")

    units = doc.drop_duplicates("unit_id")
    manifest = {
        "versi_data": v, "seed": SEED, "unit_split": "PDF atau grup PDF (unit_id)",
        "grup": args.grup, "n_uji_unit_per_matkul": N_TEST_PER_MATKUL,
        "n_baris": int(len(df)), "n_pdf": int(len(doc)), "n_unit": int(len(units)),
        "pdf_per_split": doc["Split"].value_counts().to_dict(),
        "unit_per_split": units["Split"].value_counts().to_dict(),
        "unit_uji": sorted(units.loc[units["Split"] == "uji", "unit_id"]),
        "baris_per_split": df["Split"].value_counts().to_dict(),
        "luar_cakupan_per_matkul": df[luar].groupby("Matkul").size().reindex(list(MATKUL.values()), fill_value=0).to_dict(),
        "perbaikan_otomatis": notes,
        "baris_perlu_diperbaiki_manual": int(len(perlu)),
        "sha256_qa_clean": hashlib.sha256(clean_path.read_bytes()).hexdigest(),
        "versi": {"python": platform.python_version(), "pandas": pd.__version__},
    }
    (out / f"split_manifest_{v}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()