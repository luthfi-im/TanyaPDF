"""Evaluasi end-to-end RAG TanyaPDF (OOS, sitasi halaman, dan kualitas jawaban) dengan checkpoint/resume."""
import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import DEFAULT_MODEL, SYSTEM_INSTRUCTION, TanyaPDFGenerator, answer_question
from src.retriever import DocumentRetriever, Embedder, build_or_load_embeddings, load_chunks

TOK_RE = re.compile(r"[a-z0-9]+")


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


def token_f1(pred: str, ref: str) -> float:
    p_toks = TOK_RE.findall(str(pred).lower())
    r_toks = TOK_RE.findall(str(ref).lower())
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def sha256_file(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    if n <= 0 or n >= len(df):
        return df
    luar = df[df["Dalam/luar cakupan"] == "Luar"]
    dalam = df[df["Dalam/luar cakupan"] == "Dalam"]
    n_luar = max(1, round(n * len(luar) / len(df)))
    n_luar = min(n_luar, len(luar))
    n_dalam = min(n - n_luar, len(dalam))
    s_luar = luar.sample(n=n_luar, random_state=seed)
    s_dalam = dalam.sample(n=n_dalam, random_state=seed)
    return pd.concat([s_dalam, s_luar]).sort_index()


def load_checkpoint(ckpt_path: Path) -> dict[str, dict]:
    done = {}
    if not ckpt_path.exists():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                done[rec["ID"]] = rec
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qa", default="data/processed/qa_v6_clean.csv")
    ap.add_argument("--chunks", default="data/processed/chunks_v6_cs200.jsonl")
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--llm-model", default=DEFAULT_MODEL)
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--split", default="latih", choices=["latih", "uji", "semua"])
    ap.add_argument("--sample", type=int, default=0,
                    help="Uji sampel terstratifikasi (mis. 40) sebelum jalan penuh. 0 = semua baris split.")
    ap.add_argument("--sleep", type=float, default=4.0, help="Jeda antar panggilan API (detik) untuk Free Tier.")
    ap.add_argument("--final", action="store_true",
                    help="WAJIB untuk split uji/semua. Pakai SEKALI saja setelah konfigurasi final dikunci.")
    ap.add_argument("--cache-dir", default="data/index")
    ap.add_argument("--out", default=None, help="default: data/processed/eval_rag_<split>.csv")
    a = ap.parse_args()

    if a.split != "latih" and not a.final:
        raise SystemExit("Split uji/semua DIKUNCI. Tambahkan --final hanya saat evaluasi akhir (sekali saja).")
    if a.split != "latih" and a.sample > 0:
        raise SystemExit("Jangan gunakan --sample pada evaluasi final split uji.")

    out_csv = Path(a.out or f"data/processed/eval_rag_{a.split}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_csv.with_suffix(".jsonl")

    qa = pd.read_csv(a.qa, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if a.split != "semua":
        qa = qa[qa["Split"] == a.split].copy()
    if a.sample > 0:
        qa = stratified_sample(qa, a.sample, seed=42)

    chunks = load_chunks(a.chunks)
    embedder = Embedder(a.embed_model, device="cpu")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", a.embed_model)
    cache = Path(a.cache_dir) / f"{slug}_{Path(a.chunks).stem}.npy"
    emb_all = build_or_load_embeddings(chunks, embedder, cache)

    by_doc_idx = defaultdict(list)
    for i, c in enumerate(chunks):
        by_doc_idx[c["doc_id"]].append(i)
    retrievers = {
        did: DocumentRetriever([chunks[i] for i in idxs], emb_all[idxs])
        for did, idxs in by_doc_idx.items()
    }

    prompt_sig = sha256_text(f"{a.llm_model}|{a.chunks}|{a.method}|{a.top_k}|{SYSTEM_INSTRUCTION}")
    done = load_checkpoint(ckpt_path)
    stale = [r["ID"] for r in done.values() if r.get("prompt_sig") not in (None, prompt_sig)]
    if stale:
        print(f"PERINGATAN: {len(stale)} baris di checkpoint berasal dari konfigurasi/prompt berbeda.")
        print("Gunakan --out baru atau hapus file checkpoint jika ingin evaluasi bersih.")

    todo_ids = [rid for rid in qa["ID"] if rid not in done]
    print(f"Target evaluasi: {len(qa)} baris | Sudah selesai (checkpoint): {len(qa) - len(todo_ids)} | Sisa: {len(todo_ids)}")

    if todo_ids:
        generator = TanyaPDFGenerator(model_name=a.llm_model)
        with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
            for idx_i, (_, r) in enumerate(qa.iterrows(), start=1):
                rid = r["ID"]
                if rid in done:
                    continue
                if r["doc_id"] not in retrievers:
                    print(f"  [SKIP] {rid}: doc_id {r['doc_id']} tidak punya chunk")
                    continue

                t0 = time.time()
                res = answer_question(
                    retrievers[r["doc_id"]],
                    embedder,
                    generator,
                    r["Pertanyaan"],
                    top_k=a.top_k,
                    method=a.method,
                )
                latency = round(time.time() - t0, 2)

                rec = {
                    "ID": rid,
                    "doc_id": r["doc_id"],
                    "Matkul": r["Matkul"],
                    "Bahasa_dokumen": r["Bahasa_dokumen"],
                    "cakupan": r["Dalam/luar cakupan"],
                    "target_pages": r["Halaman"],
                    "pertanyaan": r["Pertanyaan"],
                    "jawaban_acuan": r["Jawaban acuan"],
                    "pred_dalam_cakupan": bool(res["dalam_cakupan"]),
                    "pred_jawaban": res["jawaban"],
                    "pred_pages": res["halaman_sumber"],
                    "retrieved_pages": res["retrieved_pages"],
                    "top1_dense_sim": res["top1_dense_sim"],
                    "alasan_singkat": res["alasan_singkat"],
                    "latency_s": latency,
                    "prompt_sig": prompt_sig,
                }
                ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ckpt_f.flush()
                done[rid] = rec

                status = "OK" if (rec["pred_dalam_cakupan"] == (rec["cakupan"] == "Dalam")) else "SALAH_CAKUPAN"
                print(
                    f"[{idx_i:3d}/{len(qa)}] {rid:7s} | Asli={rec['cakupan']:5s} | "
                    f"Pred={'Dalam' if rec['pred_dalam_cakupan'] else 'Luar ':5s} | "
                    f"Sitasi={rec['pred_pages']} (Target={rec['target_pages']}) | {status} ({latency}s)"
                )
                if a.sleep > 0 and idx_i < len(qa):
                    time.sleep(a.sleep)

    # Kumpulkan hasil untuk baris aktif dan hitung metrik
    rows = [done[rid] for rid in qa["ID"] if rid in done]
    df = pd.DataFrame(rows)

    # Hitung metrik per baris
    ret_hits, cit_hits, cit_precs, tok_f1s = [], [], [], []
    for _, row in df.iterrows():
        if row["cakupan"] == "Dalam":
            targets = parse_pages(row["target_pages"])
            ret_p = set(row["retrieved_pages"])
            pred_p = set(row["pred_pages"])
            ret_hits.append(1.0 if (ret_p & targets) else 0.0)
            if row["pred_dalam_cakupan"] and pred_p:
                cit_hits.append(1.0 if (pred_p & targets) else 0.0)
                cit_precs.append(len(pred_p & targets) / len(pred_p))
            else:
                cit_hits.append(0.0)
                cit_precs.append(0.0)
            tok_f1s.append(token_f1(row["pred_jawaban"], row["jawaban_acuan"]) if row["pred_dalam_cakupan"] else 0.0)
        else:
            ret_hits.append(np.nan)
            cit_hits.append(np.nan)
            cit_precs.append(np.nan)
            tok_f1s.append(np.nan)

    df["retriever_hit5"] = ret_hits
    df["citation_hit"] = cit_hits
    df["citation_prec"] = cit_precs
    df["token_f1"] = tok_f1s

    # Semantic similarity (pakai query prefix simetris sesuai rekomendasi E5 untuk STS)
    dalam_mask = (df["cakupan"] == "Dalam") & (df["pred_dalam_cakupan"])
    df["semantic_sim"] = np.nan
    if dalam_mask.any():
        v_pred = embedder.encode_queries(df.loc[dalam_mask, "pred_jawaban"].tolist(), show_progress=False)
        v_ref = embedder.encode_queries(df.loc[dalam_mask, "jawaban_acuan"].tolist(), show_progress=False)
        df.loc[dalam_mask, "semantic_sim"] = np.sum(v_pred * v_ref, axis=1).round(4)

    # Simpan CSV rapi (ubah list halaman ke string agar mudah dibaca di Excel/pandas)
    out_df = df.copy()
    out_df["pred_pages"] = out_df["pred_pages"].apply(lambda x: ",".join(map(str, x)))
    out_df["retrieved_pages"] = out_df["retrieved_pages"].apply(lambda x: ",".join(map(str, x)))
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Ringkasan metrik
    y_true_oos = df["cakupan"] == "Luar"
    y_pred_oos = ~df["pred_dalam_cakupan"]
    tp_oos = int((y_true_oos & y_pred_oos).sum())
    fn_oos = int((y_true_oos & ~y_pred_oos).sum())
    tn_oos = int((~y_true_oos & ~y_pred_oos).sum())
    fp_oos = int((~y_true_oos & y_pred_oos).sum())

    oos_recall = tp_oos / max(tp_oos + fn_oos, 1)
    oos_prec = tp_oos / max(tp_oos + fp_oos, 1)
    oos_f1 = 2 * oos_prec * oos_recall / max(oos_prec + oos_recall, 1e-12)
    dalam_recall = tn_oos / max(tn_oos + fp_oos, 1)
    scope_acc = (tp_oos + tn_oos) / max(len(df), 1)

    dalam_df = df[df["cakupan"] == "Dalam"]
    ans_df = df[dalam_mask]

    summary = {
        "split": a.split, "sample": a.sample, "final": a.final,
        "llm_model": a.llm_model, "embed_model": a.embed_model,
        "method": a.method, "top_k": a.top_k,
        "qa": a.qa, "sha256_qa": sha256_file(a.qa),
        "chunks": a.chunks, "sha256_chunks": sha256_file(a.chunks),
        "prompt_sig": prompt_sig,
        "n_total": int(len(df)),
        "confusion_oos": {"TP_Luar_Tolak": tp_oos, "FN_Luar_Dijawab": fn_oos, "TN_Dalam_Dijawab": tn_oos, "FP_Dalam_SalahTolak": fp_oos},
        "metrics": {
            "scope_accuracy": round(scope_acc, 4),
            "oos_recall": round(oos_recall, 4),
            "oos_precision": round(oos_prec, 4),
            "oos_f1": round(oos_f1, 4),
            "in_scope_recall": round(dalam_recall, 4),
            "retriever_hit5_dalam": round(float(dalam_df["retriever_hit5"].mean()), 4),
            "citation_hit_all_dalam": round(float(dalam_df["citation_hit"].mean()), 4),
            "citation_hit_answered": round(float(ans_df["citation_hit"].mean()), 4) if len(ans_df) else 0.0,
            "citation_prec_answered": round(float(ans_df["citation_prec"].mean()), 4) if len(ans_df) else 0.0,
            "semantic_sim_answered": round(float(ans_df["semantic_sim"].mean()), 4) if len(ans_df) else 0.0,
            "token_f1_answered": round(float(ans_df["token_f1"].mean()), 4) if len(ans_df) else 0.0,
            "mean_latency_s": round(float(df["latency_s"].mean()), 2),
        },
    }
    out_csv.with_suffix(".config.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== HASIL EVALUASI END-TO-END RAG (Split: {a.split} | N={len(df)} | LLM: {a.llm_model}) ===")
    print("\n1. Deteksi Cakupan (Dalam vs Luar / OOS):")
    print(f"   Confusion Matrix -> TP(Luar ditolak)={tp_oos} | FN(Luar dijawab/halusinasi)={fn_oos} | TN(Dalam dijawab)={tn_oos} | FP(Dalam salah tolak)={fp_oos}")
    print(f"   Scope Accuracy : {scope_acc:.4f}")
    print(f"   OOS Recall     : {oos_recall:.4f} | OOS Precision: {oos_prec:.4f} | OOS F1: {oos_f1:.4f}")
    print(f"   In-Scope Recall: {dalam_recall:.4f}")

    print("\n2. Kualitas Sitasi & Jawaban (baris Dalam):")
    print(f"   Retriever Hit@5         : {summary['metrics']['retriever_hit5_dalam']:.4f}")
    print(f"   Citation Hit (all Dalam): {summary['metrics']['citation_hit_all_dalam']:.4f}")
    print(f"   Citation Hit (dijawab)  : {summary['metrics']['citation_hit_answered']:.4f}")
    print(f"   Citation Prec (dijawab) : {summary['metrics']['citation_prec_answered']:.4f}")
    print(f"   Semantic Sim (dijawab)  : {summary['metrics']['semantic_sim_answered']:.4f}")
    print(f"   Token F1 (dijawab)      : {summary['metrics']['token_f1_answered']:.4f}")
    print(f"   Rata-rata Latensi       : {summary['metrics']['mean_latency_s']} detik/pertanyaan")

    print("\n3. Rincian per Bahasa Dokumen (baris Dalam):")
    print(dalam_df.groupby("Bahasa_dokumen")[["retriever_hit5", "citation_hit", "semantic_sim", "token_f1"]].mean().round(4).to_string())

    print("\n4. Rincian per Mata Kuliah (baris Dalam):")
    print(dalam_df.groupby("Matkul")[["retriever_hit5", "citation_hit", "semantic_sim", "token_f1"]].mean().round(4).to_string())
    print(f"\nDetail tersimpan di: {out_csv}")


if __name__ == "__main__":
    main()