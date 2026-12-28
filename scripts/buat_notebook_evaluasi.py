import json
from pathlib import Path

def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }

def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }

cells = [
    md(r"""# Visualisasi Evaluasi Sistem TanyaPDF (Hybrid RAG)

Notebook ini menyusun tabel metrik, grafik laporan (**300 DPI** ke `notebooks/figures/`), serta analisis error untuk dataset **`v6`** dari folder `data/processed/`:
1. **Audit Dataset & Konfigurasi Eksperimen** (`doc_split_v6.csv`, `qa_v6_clean.csv`, `split_manifest_v6.json`, `.config.json`, statistik `chunks_v6*.jsonl`)
2. **Ablasi Ukuran Chunk pada Set Latih** (`chunks_v6` vs `cs300` vs `cs200`)
3. **Perbandingan Retrieval: BM25 vs Dense vs Hybrid** (`latih` vs `uji` pada `cs200`)
4. **Analisis Lintas Bahasa & Per Mata Kuliah** (`Indonesia` vs `Inggris` & per `Matkul`)
5. **Deteksi Pertanyaan Luar Cakupan (OOS)** — *Confusion Matrix* & sebaran `top1_dense_sim`
6. **Kualitas Generasi, Sitasi Halaman & Latensi End-to-End** (`eval_rag_latih.csv`, `eval_rag_uji.csv`)
7. **Analisis Error & Ekspor Ringkasan CSV** (kasus `FP_Dalam_SalahTolak`, retrieval miss, citation miss)
8. **Uji Smoke Test Live API Publik** (opsional, default nonaktif)
"""),

    code(r"""import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from IPython.display import display

# Deteksi otomatis root repo baik dijalankan dari root maupun dari notebooks/
ROOT = Path.cwd()
if not (ROOT / "data" / "processed").exists():
    ROOT = ROOT.parent
DATA_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "notebooks" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
assert DATA_DIR.exists(), f"Folder data/processed tidak ditemukan dari {Path.cwd()}"

# Gaya grafik konsisten untuk laporan akademik (300 DPI)
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
})

COLORS = {
    "bm25": "#94A3B8",      # slate
    "dense": "#3B82F6",     # blue
    "hybrid": "#0F766E",    # teal
    "latih": "#64748B",     # slate dark
    "uji": "#0F766E",       # teal
    "dalam": "#2563EB",     # royal blue
    "luar": "#DC2626",      # red
    "fp": "#F59E0B",        # amber
    "c1": "#1E3A8A",
    "c2": "#0D9488",
    "c3": "#D97706",
}

METHOD_ORDER = ["bm25", "dense", "hybrid"]
METHOD_LABELS = {
    "bm25": "BM25 (Sparse)",
    "dense": "Dense (E5-small)",
    "hybrid": "Hybrid (BM25 + Dense)",
}
RET_METRICS = ["R@1", "R@3", "R@5", "MRR@5"]

def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def to_bool(series: pd.Series) -> pd.Series:
    return series.map(
        lambda v: v if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() == "true"
    ).astype(bool)

def norm_str(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()

def load_chunk_stats(path: Path) -> dict:
    n = 0
    word_counts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("content") or obj.get("chunk_text") or ""
            if isinstance(txt, str) and txt:
                word_counts.append(len(txt.split()))
    return {
        "file": path.name,
        "n_chunks": n,
        "median_words": float(np.median(word_counts)) if word_counts else np.nan,
        "mean_words": float(np.mean(word_counts)) if word_counts else np.nan,
    }

def load_retrieval(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename)
    df["cakupan_norm"] = norm_str(df["cakupan"])
    df["method_norm"] = norm_str(df["method"])
    for col in RET_METRICS + ["top1_score", "top1_dense_sim"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def load_rag(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename)
    df["cakupan_norm"] = norm_str(df["cakupan"])
    df["pred_dalam_bool"] = to_bool(df["pred_dalam_cakupan"])
    for col in [
        "top1_dense_sim", "latency_s", "retriever_hit5",
        "citation_hit", "citation_prec", "token_f1", "semantic_sim",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def compute_oos_metrics(df_rag: pd.DataFrame) -> dict:
    # Konvensi sesuai eval_rag_*.config.json: Positif = Luar Cakupan (OOS)
    is_luar = df_rag["cakupan_norm"] == "luar"
    pred_tolak = ~df_rag["pred_dalam_bool"]
    tp = int((is_luar & pred_tolak).sum())
    fn = int((is_luar & ~pred_tolak).sum())
    tn = int((~is_luar & ~pred_tolak).sum())
    fp = int((~is_luar & pred_tolak).sum())
    total = tp + fn + tn + fp
    acc = (tp + tn) / total if total else 0.0
    rec_oos = tp / (tp + fn) if (tp + fn) else 0.0
    prec_oos = tp / (tp + fp) if (tp + fp) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1_oos = (2 * prec_oos * rec_oos) / (prec_oos + rec_oos) if (prec_oos + rec_oos) else 0.0
    return {
        "TP_Luar_Tolak": tp,
        "FN_Luar_Dijawab": fn,
        "TN_Dalam_Dijawab": tn,
        "FP_Dalam_SalahTolak": fp,
        "n_total": total,
        "Accuracy": acc,
        "OOS_Recall": rec_oos,
        "OOS_Precision": prec_oos,
        "Specificity": spec,
        "OOS_F1": f1_oos,
    }

def annotate_bars(ax, bars, fmt="{:.1f}%", scale=100.0, fontsize=8, pad=0.015):
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + pad,
            fmt.format(h * scale),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )

print(f"ROOT     : {ROOT}")
print(f"DATA_DIR : {DATA_DIR}")
print(f"FIG_DIR  : {FIG_DIR}")
"""),

    md(r"""## 1. Audit Dataset & Konfigurasi Eksperimen (`v6`)
Memverifikasi integritas dataset terkunci (`qa_v6_clean.csv`, `doc_split_v6.csv`, `perlu_diperbaiki_v6.csv`), hash file pada `.config.json`, serta statistik jumlah dan panjang kata *chunk* pada ketiga varian korpus.
"""),

    code(r"""manifest = load_json(DATA_DIR / "split_manifest_v6.json")
df_docs = pd.read_csv(DATA_DIR / "doc_split_v6.csv")
df_qa = pd.read_csv(DATA_DIR / "qa_v6_clean.csv")
df_fix = pd.read_csv(DATA_DIR / "perlu_diperbaiki_v6.csv")

print("=== Ringkasan Manifest v6 ===")
print(f"Versi data        : {manifest.get('versi_data')} | Seed: {manifest.get('seed')}")
print(f"Total QA / PDF    : {manifest.get('n_baris')} QA | {manifest.get('n_pdf')} PDF ({manifest.get('n_unit')} unit)")
print(f"Split PDF         : {manifest.get('pdf_per_split')} | Split unit: {manifest.get('unit_per_split')}")
print(f"Sisa perbaikan v6 : {len(df_fix)} baris")

chunk_files = ["chunks_v6.jsonl", "chunks_v6_cs300.jsonl", "chunks_v6_cs200.jsonl"]
df_chunk_stats = pd.DataFrame([load_chunk_stats(DATA_DIR / fn) for fn in chunk_files])
print("\n=== Statistik File Chunk ===")
display(df_chunk_stats.style.format({"n_chunks": "{:,}", "median_words": "{:.1f}", "mean_words": "{:.1f}"}))

cfg_names = [
    "eval_retrieval_latih.config.json",
    "eval_cs300_latih.config.json",
    "eval_cs200_latih.config.json",
    "eval_retrieval_uji.config.json",
    "eval_rag_latih.config.json",
    "eval_rag_uji.config.json",
]
cfg_rows = []
for name in cfg_names:
    c = load_json(DATA_DIR / name)
    cfg_rows.append({
        "config": name.replace(".config.json", ""),
        "split": c.get("split"),
        "final": c.get("final"),
        "chunks": Path(str(c.get("chunks", ""))).name,
        "n_chunks": c.get("n_chunks"),
        "n_total": c.get("n_pertanyaan", c.get("n_total")),
        "n_dalam": c.get("n_dalam"),
        "embed_model": c.get("model", c.get("embed_model")),
        "llm_model": c.get("llm_model", "-"),
        "sha256_qa_8": str(c.get("sha256_qa", ""))[:8],
        "sha256_chunks_8": str(c.get("sha256_chunks", ""))[:8],
    })
print("\n=== Rekap Konfigurasi Eksperimen ===")
display(pd.DataFrame(cfg_rows))

# Grafik 01: Distribusi Dataset v6
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Panel A: QA per Mata Kuliah (Dalam vs Luar)
ct_matkul = pd.crosstab(df_qa["Matkul"], df_qa["Dalam/luar cakupan"])
cols_order = [c for c in ["Dalam", "Luar"] if c in ct_matkul.columns] + [
    c for c in ct_matkul.columns if c not in ("Dalam", "Luar")
]
ct_matkul = ct_matkul[cols_order]
bottom = np.zeros(len(ct_matkul))
for col in ct_matkul.columns:
    vals = ct_matkul[col].values
    color = COLORS["dalam"] if str(col).lower() == "dalam" else COLORS["luar"]
    bars = axes[0].bar(ct_matkul.index, vals, bottom=bottom, label=col, color=color, width=0.6)
    for b, v, bot in zip(bars, vals, bottom):
        if v >= 5:
            axes[0].text(b.get_x() + b.get_width()/2, bot + v/2, str(int(v)),
                         ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    bottom += vals
for idx, tot in enumerate(bottom):
    axes[0].text(idx, tot + 2, f"n={int(tot)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[0].set_title("QA per Mata Kuliah")
axes[0].set_ylabel("Jumlah Pertanyaan")
axes[0].set_ylim(0, bottom.max() * 1.18)
axes[0].legend(frameon=False, title="Cakupan")
axes[0].tick_params(axis="x", rotation=15)

# Panel B: QA per Split & Bahasa Dokumen
ct_split_lang = pd.crosstab(df_qa["Split"], df_qa["Bahasa_dokumen"])
split_idx = [s for s in ["latih", "uji"] if s in ct_split_lang.index]
ct_split_lang = ct_split_lang.reindex(split_idx)
x = np.arange(len(ct_split_lang))
w = 0.34
lang_colors = {"Indonesia": COLORS["c2"], "Inggris": COLORS["c1"]}
for i, lang in enumerate(ct_split_lang.columns):
    vals = ct_split_lang[lang].values
    bars = axes[1].bar(x + (i - (len(ct_split_lang.columns) - 1)/2)*w, vals,
                       width=w, label=lang, color=lang_colors.get(lang, COLORS["c3"]))
    for b in bars:
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 2,
                     str(int(b.get_height())), ha="center", va="bottom", fontsize=8.5)
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"{s.capitalize()}\n(n={int(ct_split_lang.loc[s].sum())})" for s in ct_split_lang.index])
axes[1].set_title("QA per Split & Bahasa Dokumen")
axes[1].set_ylabel("Jumlah Pertanyaan")
axes[1].set_ylim(0, ct_split_lang.values.max() * 1.2)
axes[1].legend(frameon=False, title="Bahasa PDF")

# Panel C: Distribusi Jenis Pertanyaan
jenis_counts = df_qa["Jenis"].astype(str).value_counts().sort_values()
bars = axes[2].barh(jenis_counts.index, jenis_counts.values, color="#334155", height=0.62)
for b in bars:
    axes[2].text(b.get_width() + 1.5, b.get_y() + b.get_height()/2,
                 str(int(b.get_width())), va="center", fontsize=8.5)
axes[2].set_title("Distribusi Jenis Pertanyaan")
axes[2].set_xlabel("Jumlah Pertanyaan")
axes[2].set_xlim(0, jenis_counts.values.max() * 1.18)

fig.suptitle(f"Komposisi Dataset Evaluasi TanyaPDF v6 (n={len(df_qa)} QA, {len(df_docs)} PDF)", y=1.03, fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "01_distribusi_dataset.png")
plt.show()
"""),

    md(r"""## 2. Ablasi Ukuran Chunk pada Set Latih (`chunks_v6` vs `cs300` vs `cs200`)
Membandingkan performa *retrieval* (pertanyaan **Dalam Cakupan**) across ketiga konfigurasi ukuran *chunk* pada set `latih` untuk memilih ukuran *chunk* optimal sebelum evaluasi akhir di set `uji`.
"""),

    code(r"""ret_files_latih = [
    ("chunks_v6.jsonl", "Baseline", "eval_retrieval_latih.csv"),
    ("chunks_v6_cs300.jsonl", "cs300", "eval_cs300_latih.csv"),
    ("chunks_v6_cs200.jsonl", "cs200", "eval_cs200_latih.csv"),
]
chunk_lookup = df_chunk_stats.set_index("file")["n_chunks"].to_dict()

rows_ablation = []
labels_ablation = []
for cfile, short_name, csv_name in ret_files_latih:
    n_ch = int(chunk_lookup[cfile])
    cfg_label = f"{short_name}\n(n={n_ch:,})"
    labels_ablation.append(cfg_label)
    df_r = load_retrieval(csv_name)
    df_in = df_r[df_r["cakupan_norm"] == "dalam"]
    for m in METHOD_ORDER:
        sub = df_in[df_in["method_norm"] == m]
        if sub.empty:
            continue
        row = {"config": short_name, "label": cfg_label, "n_chunks": n_ch, "method": m, "n_q": len(sub)}
        for met in RET_METRICS:
            row[met] = sub[met].mean()
        rows_ablation.append(row)

df_ablation = pd.DataFrame(rows_ablation)
print("=== Hasil Ablasi Ukuran Chunk — Set Latih (Dalam Cakupan) ===")
display(
    df_ablation.drop(columns=["label"]).style.format({
        "n_chunks": "{:,}", "R@1": "{:.2%}", "R@3": "{:.2%}", "R@5": "{:.2%}", "MRR@5": "{:.4f}"
    })
)

# Grafik 02: Perbandingan ukuran chunk per metode
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), sharey=True)
cfg_colors = [COLORS["c1"], COLORS["c3"], COLORS["c2"]]
x = np.arange(len(RET_METRICS))
w = 0.25

for ax, m in zip(axes, METHOD_ORDER):
    sub_m = df_ablation[df_ablation["method"] == m]
    for i, (_, short_name, _) in enumerate(ret_files_latih):
        r = sub_m[sub_m["config"] == short_name]
        if r.empty:
            continue
        vals = [r[met].values[0] for met in RET_METRICS]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=labels_ablation[i].replace("\n", " "), color=cfg_colors[i])
        annotate_bars(ax, bars, fmt="{:.1f}", scale=100.0, fontsize=7.2, pad=0.012)
    ax.set_xticks(x)
    ax.set_xticklabels(RET_METRICS)
    ax.set_title(METHOD_LABELS[m])
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    if ax == axes[0]:
        ax.set_ylabel("Skor Retrieval (%)")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
fig.suptitle("Ablasi Ukuran Chunk pada Set Latih (Nilai label dalam %)", y=1.06, fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(FIG_DIR / "02_perbandingan_chunk_size_latih.png")
plt.show()
"""),

    md(r"""## 3. Perbandingan Metode Retrieval: BM25 vs Dense vs Hybrid (`cs200`)
Evaluasi utama pada **set uji** (`eval_retrieval_uji.csv`, terkunci pada `chunks_v6_cs200.jsonl`) serta pengecekan generalisasi **Latih vs Uji** untuk metode **Hybrid**.
"""),

    code(r"""df_ret_latih = load_retrieval("eval_cs200_latih.csv")
df_ret_uji = load_retrieval("eval_retrieval_uji.csv")

def summarize_ret_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    df_in = df[df["cakupan_norm"] == "dalam"]
    out = []
    for m in METHOD_ORDER:
        sub = df_in[df_in["method_norm"] == m]
        if sub.empty:
            continue
        rec = {"Split": split_name, "Metode": METHOD_LABELS[m], "method": m, "n_dalam": len(sub)}
        for met in RET_METRICS:
            rec[met] = sub[met].mean()
        out.append(rec)
    return pd.DataFrame(out)

df_ret_summary = pd.concat([
    summarize_ret_split(df_ret_latih, "Latih (cs200)"),
    summarize_ret_split(df_ret_uji, "Uji (cs200)"),
], ignore_index=True)

print("=== Perbandingan Metode Retrieval (cs200, Dalam Cakupan) ===")
display(
    df_ret_summary.drop(columns=["method"]).style.format({
        "R@1": "{:.2%}", "R@3": "{:.2%}", "R@5": "{:.2%}", "MRR@5": "{:.4f}"
    })
)

# Selisih kenaikan Hybrid pada set uji (dalam poin persentase)
uji_idx = df_ret_summary[df_ret_summary["Split"] == "Uji (cs200)"].set_index("method")
if {"bm25", "dense", "hybrid"}.issubset(uji_idx.index):
    print("\nKenaikan Hybrid pada Set Uji (poin persentase / Δ):")
    for met in RET_METRICS:
        d_bm25 = (uji_idx.loc["hybrid", met] - uji_idx.loc["bm25", met]) * 100
        d_dense = (uji_idx.loc["hybrid", met] - uji_idx.loc["dense", met]) * 100
        print(f"  {met:5s}: {d_bm25:+6.2f} pp vs BM25 | {d_dense:+6.2f} pp vs Dense")

# Grafik 03: Set Uji (BM25 vs Dense vs Hybrid) & Generalisasi Hybrid (Latih vs Uji)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), sharey=True)
x = np.arange(len(RET_METRICS))
w = 0.25

sub_uji = df_ret_summary[df_ret_summary["Split"] == "Uji (cs200)"]
n_uji_dalam = int(sub_uji["n_dalam"].iloc[0])
for i, m in enumerate(METHOD_ORDER):
    r = sub_uji[sub_uji["method"] == m]
    if r.empty:
        continue
    vals = [r[met].values[0] for met in RET_METRICS]
    bars = axes[0].bar(x + (i - 1) * w, vals, width=w, label=METHOD_LABELS[m], color=COLORS[m])
    annotate_bars(axes[0], bars, fmt="{:.1f}%", scale=100.0, fontsize=7.6, pad=0.015)
axes[0].set_xticks(x)
axes[0].set_xticklabels(RET_METRICS)
axes[0].set_title(f"Set Uji — BM25 vs Dense vs Hybrid (n={n_uji_dalam})")
axes[0].set_ylabel("Skor Retrieval (%)")
axes[0].set_ylim(0, 1.15)
axes[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
axes[0].legend(frameon=False, loc="lower right")

w2 = 0.34
for i, (spl, col) in enumerate([("Latih (cs200)", COLORS["latih"]), ("Uji (cs200)", COLORS["uji"])]):
    r = df_ret_summary[(df_ret_summary["Split"] == spl) & (df_ret_summary["method"] == "hybrid")]
    if r.empty:
        continue
    n_spl = int(r["n_dalam"].iloc[0])
    vals = [r[met].values[0] for met in RET_METRICS]
    bars = axes[1].bar(x + (i - 0.5) * w2, vals, width=w2, label=f"{spl} (n={n_spl})", color=col)
    annotate_bars(axes[1], bars, fmt="{:.2f}%", scale=100.0, fontsize=8, pad=0.015)
axes[1].set_xticks(x)
axes[1].set_xticklabels(RET_METRICS)
axes[1].set_title("Generalisasi Hybrid (Latih vs Uji)")
axes[1].set_ylim(0, 1.15)
axes[1].legend(frameon=False, loc="lower right")

fig.suptitle("Performa Retrieval pada Konfigurasi Terpilih (chunks_v6_cs200)", y=1.03, fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "03_perbandingan_retrieval_uji.png")
plt.show()
"""),

    md(r"""## 4. Analisis Lintas Bahasa & Per Mata Kuliah (Hybrid `cs200`)
Karena kueri pengguna berbahasa Indonesia sementara sebagian PDF berbahasa Inggris, bagian ini mengevaluasi stabilitas *retrieval* lintas bahasa serta performa pada setiap mata kuliah (`Matkul`).
"""),

    code(r"""df_hyb_uji = df_ret_uji[(df_ret_uji["cakupan_norm"] == "dalam") & (df_ret_uji["method_norm"] == "hybrid")].copy()
df_hyb_lat = df_ret_latih[(df_ret_latih["cakupan_norm"] == "dalam") & (df_ret_latih["method_norm"] == "hybrid")].copy()

def group_ret_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col, sort=True):
        rows.append({
            group_col: g,
            "n": len(sub),
            "R@1": sub["R@1"].mean(),
            "R@3": sub["R@3"].mean(),
            "R@5": sub["R@5"].mean(),
            "MRR@5": sub["MRR@5"].mean(),
        })
    return pd.DataFrame(rows)

print("=== Per Bahasa Dokumen — Set Uji (Hybrid cs200) ===")
tbl_lang_uji = group_ret_table(df_hyb_uji, "Bahasa_dokumen")
display(tbl_lang_uji.style.format({"R@1": "{:.2%}", "R@3": "{:.2%}", "R@5": "{:.2%}", "MRR@5": "{:.4f}"}))

print("\n=== Per Mata Kuliah — Set Uji (Hybrid cs200) ===")
tbl_matkul_uji = group_ret_table(df_hyb_uji, "Matkul")
display(tbl_matkul_uji.style.format({"R@1": "{:.2%}", "R@3": "{:.2%}", "R@5": "{:.2%}", "MRR@5": "{:.4f}"}))

# Grafik 04: Lintas bahasa & per Matkul pada set uji (bandingkan R@1, R@5, MRR@5)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), sharey=True)
plot_mets = ["R@1", "R@5", "MRR@5"]
met_colors = [COLORS["c1"], COLORS["c2"], COLORS["c3"]]
w = 0.25

for ax, tbl, grp_col, title in [
    (axes[0], tbl_lang_uji, "Bahasa_dokumen", "Set Uji per Bahasa Dokumen (Hybrid cs200)"),
    (axes[1], tbl_matkul_uji, "Matkul", "Set Uji per Mata Kuliah (Hybrid cs200)"),
]:
    x = np.arange(len(tbl))
    for i, met in enumerate(plot_mets):
        bars = ax.bar(x + (i - 1) * w, tbl[met].values, width=w, label=met, color=met_colors[i])
        annotate_bars(ax, bars, fmt="{:.1f}%", scale=100.0, fontsize=7.6, pad=0.015)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{row[grp_col]}\n(n={int(row['n'])})" for _, row in tbl.iterrows()])
    ax.set_title(title)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    if ax == axes[0]:
        ax.set_ylabel("Skor (%)")
    ax.legend(frameon=False, loc="lower right")

fig.suptitle("Analisis Retrieval Lintas Bahasa dan Antar Mata Kuliah", y=1.03, fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "04_retrieval_per_matkul_bahasa.png")
plt.show()
"""),

    md(r"""## 5. Deteksi Pertanyaan Luar Cakupan (OOS) & *Confusion Matrix*
Sesuai konvensi `eval_rag_*.config.json`, kelas **Positif = Luar Cakupan (OOS)** dan kelas **Negatif = Dalam Cakupan**:
* **TP (`TP_Luar_Tolak`)**: pertanyaan luar cakupan berhasil ditolak
* **FN (`FN_Luar_Dijawab`)**: pertanyaan luar cakupan malah dijawab (risiko halusinasi)
* **TN (`TN_Dalam_Dijawab`)**: pertanyaan dalam cakupan berhasil dijawab
* **FP (`FP_Dalam_SalahTolak`)**: pertanyaan dalam cakupan keliru ditolak (*false refusal*)
"""),

    code(r"""df_rag_latih = load_rag("eval_rag_latih.csv")
df_rag_uji = load_rag("eval_rag_uji.csv")
cfg_rag_latih = load_json(DATA_DIR / "eval_rag_latih.config.json")
cfg_rag_uji = load_json(DATA_DIR / "eval_rag_uji.config.json")

oos_latih = compute_oos_metrics(df_rag_latih)
oos_uji = compute_oos_metrics(df_rag_uji)

# Verifikasi silang dengan confusion_oos pada file .config.json
for label, res, cfg in [("latih", oos_latih, cfg_rag_latih), ("uji", oos_uji, cfg_rag_uji)]:
    expected = cfg.get("confusion_oos", {})
    for k, v in expected.items():
        assert res[k] == v, f"Mismatch {label} {k}: CSV={res[k]} vs config={v}"
print("Verifikasi silang confusion_oos CSV vs .config.json: COCOK.")

df_oos_summary = pd.DataFrame([
    {"Split": "Latih", **oos_latih},
    {"Split": "Uji", **oos_uji},
])
display(df_oos_summary.style.format({
    "Accuracy": "{:.2%}", "OOS_Recall": "{:.2%}",
    "OOS_Precision": "{:.2%}", "Specificity": "{:.2%}", "OOS_F1": "{:.2%}",
}))

# Grafik 05: Confusion Matrix Heatmap (Latih vs Uji)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, res, title in [
    (axes[0], oos_latih, f"Set Latih (n={res['n_total']})" if False else f"Set Latih (n={oos_latih['n_total']})"),
    (axes[1], oos_uji, f"Set Uji (n={oos_uji['n_total']})"),
]:
    mat = np.array([
        [res["TP_Luar_Tolak"], res["FN_Luar_Dijawab"]],
        [res["FP_Dalam_SalahTolak"], res["TN_Dalam_Dijawab"]],
    ], dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    mat_pct = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0) * 100

    ax.imshow(mat_pct, cmap="Blues", vmin=0, vmax=100)
    cell_labels = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            txt_color = "white" if mat_pct[i, j] > 55 else "#0F172A"
            ax.text(
                j, i,
                f"{cell_labels[i][j]}: {int(mat[i, j])}\n({mat_pct[i, j]:.1f}%)",
                ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold",
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Ditolak\n(Pred: OOS)", "Dijawab\n(Pred: Dalam)"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Aktual:\nLuar (OOS)", "Aktual:\nDalam"])
    ax.set_title(
        f"{title}\nAkurasi {res['Accuracy']:.2%} | Recall OOS {res['OOS_Recall']:.1%} | F1 OOS {res['OOS_F1']:.1%}",
        fontsize=10.5,
    )
    ax.grid(False)

fig.suptitle("Confusion Matrix Deteksi Pertanyaan Luar Cakupan (OOS)", y=1.04, fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "05_confusion_matrix_oos.png")
plt.show()

# Grafik 06: Sebaran top1_dense_sim (Dalam Dijawab vs Salah Tolak FP vs Luar Ditolak TP)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
for ax, df_r, title in [
    (axes[0], df_rag_latih, f"Set Latih (n={len(df_rag_latih)})"),
    (axes[1], df_rag_uji, f"Set Uji (n={len(df_rag_uji)})"),
]:
    s_dalam_ok = df_r[(df_r["cakupan_norm"] == "dalam") & (df_r["pred_dalam_bool"])]["top1_dense_sim"].dropna()
    s_dalam_fp = df_r[(df_r["cakupan_norm"] == "dalam") & (~df_r["pred_dalam_bool"])]["top1_dense_sim"].dropna()
    s_luar_tp = df_r[(df_r["cakupan_norm"] == "luar") & (~df_r["pred_dalam_bool"])]["top1_dense_sim"].dropna()

    bins = np.linspace(
        min(df_r["top1_dense_sim"].min(), 0.65),
        max(df_r["top1_dense_sim"].max(), 0.95),
        18,
    )
    ax.hist(s_dalam_ok, bins=bins, alpha=0.55, color=COLORS["dalam"], label=f"Dalam → Dijawab (n={len(s_dalam_ok)})")
    ax.hist(s_luar_tp, bins=bins, alpha=0.60, color=COLORS["luar"], label=f"Luar → Ditolak (n={len(s_luar_tp)})")
    if len(s_dalam_fp):
        for k, val in enumerate(s_dalam_fp):
            ax.axvline(val, color=COLORS["fp"], linestyle="--", linewidth=1.4,
                       label=f"Dalam → Salah Tolak / FP (n={len(s_dalam_fp)})" if k == 0 else None)
    ax.set_title(title)
    ax.set_xlabel("top1_dense_sim (Cosine Similarity)")
    ax.set_ylabel("Jumlah Pertanyaan")
    ax.legend(frameon=False, fontsize=8.5)

fig.suptitle("Distribusi Skor Kemiripan Dense (top1_dense_sim): Dalam vs Luar Cakupan", y=1.03, fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "06_distribusi_dense_sim_oos.png")
plt.show()
"""),

    md(r"""## 6. Kualitas Generasi, Sitasi Halaman & Latensi Hybrid RAG End-to-End
Menampilkan metrik akhir `retriever_hit5`, `citation_hit`, `citation_prec`, `semantic_sim`, dan `token_f1` baik untuk **semua pertanyaan Dalam Cakupan** maupun khusus **Dalam & Dijawab**, disertai distribusi latensi (`latency_s`) dan perbandingan `semantic_sim` vs `token_f1`.
"""),

    code(r"""RAG_METRICS = ["retriever_hit5", "citation_hit", "citation_prec", "semantic_sim", "token_f1"]
RAG_LABELS = ["Retriever\nHit@5", "Citation\nHit", "Citation\nPrecision", "Semantic\nSimilarity", "Token\nF1"]

def summarize_rag_metrics(df_r: pd.DataFrame, split_name: str, subset_name: str, mask: pd.Series) -> dict:
    sub = df_r[mask]
    rec = {"Split": split_name, "Subset": subset_name, "n": len(sub)}
    for m in RAG_METRICS:
        rec[m] = sub[m].mean()
    return rec

rag_rows = [
    summarize_rag_metrics(df_rag_latih, "Latih", "Semua Dalam", df_rag_latih["cakupan_norm"] == "dalam"),
    summarize_rag_metrics(df_rag_latih, "Latih", "Dalam & Dijawab", (df_rag_latih["cakupan_norm"] == "dalam") & df_rag_latih["pred_dalam_bool"]),
    summarize_rag_metrics(df_rag_uji, "Uji", "Semua Dalam", df_rag_uji["cakupan_norm"] == "dalam"),
    summarize_rag_metrics(df_rag_uji, "Uji", "Dalam & Dijawab", (df_rag_uji["cakupan_norm"] == "dalam") & df_rag_uji["pred_dalam_bool"]),
]
df_rag_summary = pd.DataFrame(rag_rows)
print("=== Ringkasan Metrik End-to-End Hybrid RAG ===")
display(df_rag_summary.style.format({m: "{:.4f}" for m in RAG_METRICS}))

lat_rows = []
for name, df_r in [("Latih", df_rag_latih), ("Uji", df_rag_uji)]:
    s = df_r["latency_s"].dropna()
    lat_rows.append({
        "Split": name, "n": len(s), "Mean (s)": s.mean(),
        "Median (s)": s.median(), "P95 (s)": s.quantile(0.95),
        "Min (s)": s.min(), "Max (s)": s.max(),
    })
print("\n=== Statistik Latensi (detik) ===")
display(pd.DataFrame(lat_rows).style.format({
    "Mean (s)": "{:.2f}", "Median (s)": "{:.2f}", "P95 (s)": "{:.2f}", "Min (s)": "{:.2f}", "Max (s)": "{:.2f}"
}))

# Grafik 07: Metrik RAG End-to-End + Histogram Latensi
fig, axes = plt.subplots(1, 2, figsize=(14, 4.7))
x = np.arange(len(RAG_METRICS))
w = 0.35
for i, (spl, col) in enumerate([("Latih", COLORS["latih"]), ("Uji", COLORS["uji"])]):
    r = df_rag_summary[(df_rag_summary["Split"] == spl) & (df_rag_summary["Subset"] == "Dalam & Dijawab")]
    n_s = int(r["n"].iloc[0])
    vals = [r[m].values[0] for m in RAG_METRICS]
    bars = axes[0].bar(x + (i - 0.5) * w, vals, width=w, label=f"{spl} (n={n_s})", color=col)
    annotate_bars(axes[0], bars, fmt="{:.2f}", scale=1.0, fontsize=7.6, pad=0.015)
axes[0].set_xticks(x)
axes[0].set_xticklabels(RAG_LABELS)
axes[0].set_ylim(0, 1.15)
axes[0].set_ylabel("Skor (0–1)")
axes[0].set_title("Kualitas Generasi & Sitasi (Dalam & Dijawab)")
axes[0].legend(frameon=False, loc="lower left")

lat_uji = df_rag_uji["latency_s"].dropna()
lat_lat = df_rag_latih["latency_s"].dropna()
bins_l = np.linspace(0, max(lat_uji.max(), lat_lat.quantile(0.99)), 20)
axes[1].hist(lat_lat, bins=bins_l, density=True, alpha=0.35, color=COLORS["latih"], label="Latih (densitas)")
axes[1].hist(lat_uji, bins=bins_l, density=True, alpha=0.60, color=COLORS["uji"], label="Uji (densitas)")
axes[1].axvline(lat_uji.median(), color="#0F172A", linestyle="--", linewidth=1.5,
                label=f"Median Uji: {lat_uji.median():.2f} s")
axes[1].axvline(lat_uji.quantile(0.95), color=COLORS["luar"], linestyle=":", linewidth=1.6,
                label=f"P95 Uji: {lat_uji.quantile(0.95):.2f} s")
axes[1].set_title("Distribusi Latensi Respons API / LLM")
axes[1].set_xlabel("Latensi (detik)")
axes[1].set_ylabel("Densitas")
axes[1].legend(frameon=False, fontsize=8.5)

fig.suptitle("Evaluasi End-to-End Hybrid RAG & Latensi Respons", y=1.03, fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "07_metrik_rag_end_to_end.png")
plt.show()

# Grafik 08: Scatter semantic_sim vs token_f1 pada Set Uji (Dalam & Dijawab)
sub_uji_ans = df_rag_uji[(df_rag_uji["cakupan_norm"] == "dalam") & df_rag_uji["pred_dalam_bool"]].copy()
fig, ax = plt.subplots(figsize=(6.8, 5.2))
for lang, grp in sub_uji_ans.groupby("Bahasa_dokumen"):
    color = COLORS["c1"] if lang == "Inggris" else COLORS["c2"]
    ax.scatter(grp["token_f1"], grp["semantic_sim"], s=58, alpha=0.82,
               color=color, edgecolor="white", linewidth=0.6, label=f"PDF {lang} (n={len(grp)})")
ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Garis y = x")
ax.set_xlim(0, 1.02)
ax.set_ylim(0.4, 1.03)
ax.set_xlabel("Token F1 (kecocokan leksikal)")
ax.set_ylabel("Semantic Similarity (kecocokan makna)")
ax.set_title("Semantic Similarity vs Token F1 — Set Uji (Dalam & Dijawab)")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
fig.savefig(FIG_DIR / "08_semantic_vs_token_f1.png")
plt.show()
"""),

    md(r"""## 7. Analisis Error & Ekspor Ringkasan
Menginspeksi seluruh kasus `FP_Dalam_SalahTolak`, kegagalan *retrieval* (`R@5 == 0`), dan sitasi tidak tepat (`citation_hit == 0`) untuk bahan **Pembahasan / Analisis Error** pada laporan, sekaligus menyimpan ringkasan angka ke CSV.
"""),

    code(r"""err_cols = [
    "ID", "doc_id", "Matkul", "Bahasa_dokumen",
    "target_pages", "retrieved_pages", "top1_dense_sim",
    "pertanyaan", "alasan_singkat",
]

fp_uji = df_rag_uji[(df_rag_uji["cakupan_norm"] == "dalam") & (~df_rag_uji["pred_dalam_bool"])]
print(f"=== FP Dalam → Salah Tolak pada Set Uji (n={len(fp_uji)}) ===")
if len(fp_uji):
    display(fp_uji[[c for c in err_cols if c in fp_uji.columns]])

fp_lat = df_rag_latih[(df_rag_latih["cakupan_norm"] == "dalam") & (~df_rag_latih["pred_dalam_bool"])]
print(f"\n=== FP Dalam → Salah Tolak pada Set Latih (n={len(fp_lat)}) ===")
if len(fp_lat):
    display(fp_lat[[c for c in err_cols if c in fp_lat.columns]])

miss_ret_uji = df_hyb_uji[df_hyb_uji["R@5"] == 0]
print(f"\n=== Retrieval Miss (R@5 == 0) pada Set Uji — Hybrid cs200 (n={len(miss_ret_uji)}) ===")
if len(miss_ret_uji):
    display(miss_ret_uji[["ID", "doc_id", "Matkul", "Bahasa_dokumen", "top1_dense_sim", "top5_pages"]])

miss_cit_uji = df_rag_uji[
    (df_rag_uji["cakupan_norm"] == "dalam") & df_rag_uji["pred_dalam_bool"] & (df_rag_uji["citation_hit"] == 0)
]
print(f"\n=== Citation Miss (citation_hit == 0, Dalam & Dijawab) — Set Uji (n={len(miss_cit_uji)}) ===")
if len(miss_cit_uji):
    display(miss_cit_uji[["ID", "doc_id", "Matkul", "target_pages", "pred_pages", "retrieved_pages", "alasan_singkat"]])

# Simpan ringkasan CSV untuk rujukan cepat penulisan laporan
out_csv = FIG_DIR / "ringkasan_metrik_tanyapdf.csv"
df_ret_summary.to_csv(out_csv, index=False, encoding="utf-8")
print(f"\nRingkasan retrieval tersimpan di: {out_csv}")
print("Daftar gambar 300 DPI:")
for p in sorted(FIG_DIR.glob("*.png")):
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
"""),

    md(r"""## 8. Uji Smoke Test Live API Publik (Opsional)
Ubah `RUN_LIVE_API_TEST = True` jika ingin langsung menguji endpoint publik **`https://lumynix05-tanyapdf-api.hf.space`** dari notebook (default `False` supaya *Run All* tetap cepat dan tidak memakai kuota Gemini).
"""),

    code(r"""RUN_LIVE_API_TEST = False
API_BASE = "https://lumynix05-tanyapdf-api.hf.space"

def http_json(url: str, payload: dict | None = None, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json; charset=utf-8"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

if RUN_LIVE_API_TEST:
    print("GET /health:", http_json(f"{API_BASE}/health"))
    for label, q in [
        ("Dalam Cakupan", "Apa perbedaan sparse retrieval dan dense retrieval?"),
        ("Luar Cakupan (OOS)", "Apa itu algoritma HNSW untuk pencarian nearest neighbor?"),
    ]:
        res = http_json(f"{API_BASE}/api/ask", {
            "doc_id": "sample_nlp_ir",
            "question": q,
            "top_k": 5,
        })
        print(f"\n--- {label} ---")
        print("dalam_cakupan :", res["dalam_cakupan"], "| halaman:", res["halaman_sumber"], "| latency:", res["latency_s"], "s")
        print("jawaban       :", res["jawaban"])
else:
    print("Live API test dilewati (ubah RUN_LIVE_API_TEST = True untuk menguji endpoint publik).")
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path("notebooks") / "visualisasi_evaluasi.ipynb"
out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Berhasil membuat: {out_path.resolve()} ({len(cells)} cells)")
