import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Eraser,
  FileText,
  Loader2,
  Menu,
  PanelRightClose,
  PanelRightOpen,
  Send,
  Sparkles,
} from "lucide-react";

function AssistantMessage({ msg, onJumpToPage }) {
  const [openCitations, setOpenCitations] = useState(false);

  if (msg.error) {
    return (
      <div className="flex justify-start">
        <div className="max-w-2xl rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          <p className="font-semibold">Gagal memproses pertanyaan</p>
          <p className="mt-1 text-xs text-rose-700">{msg.error}</p>
        </div>
      </div>
    );
  }

  const res = msg.data;
  const inScope = Boolean(res.dalam_cakupan);
  const pages = Array.isArray(res.halaman_sumber) ? res.halaman_sumber : [];
  const citations = Array.isArray(res.citations) ? res.citations : [];
  const retrieved = Array.isArray(res.retrieved_pages) ? res.retrieved_pages : [];

  return (
    <div className="flex justify-start">
      <div className="w-full max-w-3xl rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        {/* Badge Cakupan */}
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
              inScope
                ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                : "border-rose-200 bg-rose-50 text-rose-700"
            }`}
          >
            {inScope ? (
              <CheckCircle2 className="h-3.5 w-3.5" />
            ) : (
              <AlertTriangle className="h-3.5 w-3.5" />
            )}
            {inScope ? "Dalam Cakupan Dokumen" : "Luar Cakupan (OOS)"}
          </span>

          <div className="flex items-center gap-3 text-[11px] font-medium text-slate-500">
            {typeof res.top1_dense_sim === "number" && (
              <span>Dense sim: {res.top1_dense_sim.toFixed(4)}</span>
            )}
            {typeof res.latency_s === "number" && (
              <span className="inline-flex items-center gap-1">
                <Clock className="h-3 w-3" />
                {res.latency_s.toFixed(2)} dtk
              </span>
            )}
          </div>
        </div>

        {/* Jawaban */}
        <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
          {res.jawaban}
        </p>

        {/* Alasan singkat */}
        {res.alasan_singkat && (
          <p className="mt-2.5 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
            <span className="font-semibold text-slate-700">Catatan: </span>
            {res.alasan_singkat}
          </p>
        )}

        {/* Pill Halaman Sumber */}
        {pages.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold text-slate-500">
              Sumber:
            </span>
            {pages.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => onJumpToPage(p)}
                className="inline-flex items-center gap-1 rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 text-xs font-semibold text-teal-800 transition hover:bg-teal-100"
              >
                <FileText className="h-3 w-3" />
                Hal. {p}
              </button>
            ))}
          </div>
        )}

        {/* Akordeon Bukti Potongan Teks */}
        {citations.length > 0 && (
          <div className="mt-3 border-t border-slate-100 pt-2.5">
            <button
              type="button"
              onClick={() => setOpenCitations((v) => !v)}
              className="flex w-full items-center justify-between text-xs font-semibold text-slate-600 transition hover:text-teal-700"
            >
              <span>Bukti Sitasi Teks ({citations.length} potongan)</span>
              {openCitations ? (
                <ChevronUp className="h-4 w-4" />
              ) : (
                <ChevronDown className="h-4 w-4" />
              )}
            </button>

            {openCitations && (
              <div className="mt-2 space-y-2">
                {citations.map((cit, idx) => (
                  <div
                    key={cit.chunk_id || idx}
                    className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs"
                  >
                    <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-slate-500">
                        {cit.chunk_id}
                      </span>
                      <button
                        type="button"
                        onClick={() => onJumpToPage(cit.page)}
                        className="font-semibold text-teal-700 hover:underline"
                      >
                        Buka Hal. {cit.page}
                      </button>
                    </div>
                    <p className="whitespace-pre-wrap leading-relaxed text-slate-700">
                      {cit.snippet}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Urutan Halaman Top-K */}
        {retrieved.length > 0 && (
          <p className="mt-2.5 text-[11px] text-slate-400">
            Halaman terambil (top-{retrieved.length}): {retrieved.join(", ")}
          </p>
        )}
      </div>
    </div>
  );
}

export default function ChatPanel({
  activeDoc,
  messages,
  asking,
  topK,
  onChangeTopK,
  onAsk,
  onClearChat,
  onJumpToPage,
  onOpenSidebar,
  showPdf,
  onTogglePdf,
}) {
  const [input, setInput] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, asking]);

  const handleSubmit = (e) => {
    e?.preventDefault();
    const q = input.trim();
    if (!activeDoc || asking || q.length < 2) return;
    setInput("");
    onAsk(q);
  };

  const suggested =
    activeDoc?.suggested_questions?.length > 0
      ? activeDoc.suggested_questions
      : activeDoc
      ? [
          {
            label: "Ringkasan Utama",
            question: `Apa saja topik utama yang dibahas pada dokumen ${
              activeDoc.title || activeDoc.filename
            }?`,
          },
          {
            label: "Uji Luar Cakupan (OOS)",
            question:
              "Bagaimana cara membuat kue nastar nanas yang lembut untuk lebaran?",
          },
        ]
      : [];

  return (
    <section className="flex h-full min-w-0 flex-1 flex-col bg-slate-50">
      {/* Header Dokumen Aktif */}
      <header className="flex items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenSidebar}
            className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            aria-label="Buka daftar dokumen"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0">
            <h2 className="truncate text-sm font-bold text-slate-900">
              {activeDoc ? activeDoc.title || activeDoc.filename : "Pilih Dokumen PDF"}
            </h2>
            {activeDoc && (
              <p className="truncate text-xs text-slate-500">
                {activeDoc.filename} · {activeDoc.total_pages ?? "-"} halaman ·{" "}
                {activeDoc.total_chunks ?? "-"} chunk
              </p>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <label className="hidden items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-600 sm:flex">
            <span>Top-K</span>
            <select
              value={topK}
              onChange={(e) => onChangeTopK(Number(e.target.value))}
              className="bg-transparent font-semibold text-slate-800 outline-none"
            >
              {[3, 5, 7, 10].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </label>

          {messages.length > 0 && (
            <button
              type="button"
              onClick={onClearChat}
              title="Bersihkan percakapan dokumen ini"
              className="rounded-lg border border-slate-200 p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800"
            >
              <Eraser className="h-4 w-4" />
            </button>
          )}

          {activeDoc && (
            <button
              type="button"
              onClick={onTogglePdf}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100"
            >
              {showPdf ? (
                <>
                  <PanelRightClose className="h-4 w-4" />
                  <span className="hidden sm:inline">Tutup PDF</span>
                </>
              ) : (
                <>
                  <PanelRightOpen className="h-4 w-4" />
                  <span className="hidden sm:inline">Lihat PDF</span>
                </>
              )}
            </button>
          )}
        </div>
      </header>

      {/* Area Percakapan */}
      <div className="flex-1 overflow-y-auto px-4 py-5">
        {!activeDoc ? (
          <div className="mx-auto flex h-full max-w-md flex-col items-center justify-center text-center">
            <div className="rounded-2xl bg-teal-50 p-4 text-teal-600">
              <FileText className="h-8 w-8" />
            </div>
            <h3 className="mt-4 text-base font-bold text-slate-800">
              Belum ada dokumen dipilih
            </h3>
            <p className="mt-1 text-sm text-slate-500">
              Pilih salah satu PDF contoh di sidebar atau unggah dokumen PDF baru untuk mulai bertanya.
            </p>
          </div>
        ) : messages.length === 0 ? (
          <div className="mx-auto flex max-w-2xl flex-col items-center justify-center py-8 text-center">
            <div className="rounded-2xl bg-teal-50 p-3.5 text-teal-600">
              <Sparkles className="h-7 w-7" />
            </div>
            <h3 className="mt-4 text-lg font-bold text-slate-900">
              Tanyakan apa saja dari dokumen ini
            </h3>
            <p className="mt-1.5 max-w-lg text-sm text-slate-500">
              Sistem mencari potongan teks relevan menggunakan <b>BM25 + multilingual-e5-small</b>,
              lalu menjawab dengan sitasi halaman atau menolak otomatis pertanyaan di luar cakupan.
            </p>

            {suggested.length > 0 && (
              <div className="mt-6 grid w-full gap-2.5 sm:grid-cols-2">
                {suggested.map((item, idx) => (
                  <button
                    key={idx}
                    type="button"
                    disabled={asking}
                    onClick={() => onAsk(item.question)}
                    className="rounded-xl border border-slate-200 bg-white p-3.5 text-left transition hover:border-teal-400 hover:bg-teal-50/40 disabled:opacity-60"
                  >
                    <p className="text-[11px] font-bold uppercase tracking-wide text-teal-700">
                      {item.label}
                    </p>
                    <p className="mt-1 text-xs leading-relaxed text-slate-700">
                      {item.question}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="mx-auto flex max-w-3xl flex-col gap-4">
            {messages.map((msg) =>
              msg.role === "user" ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-xl rounded-2xl rounded-tr-sm bg-teal-700 px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm">
                    {msg.text}
                  </div>
                </div>
              ) : (
                <AssistantMessage
                  key={msg.id}
                  msg={msg}
                  onJumpToPage={onJumpToPage}
                />
              )
            )}

            {asking && (
              <div className="flex justify-start">
                <div className="inline-flex items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-3 text-xs font-medium text-slate-600 shadow-sm">
                  <Loader2 className="h-4 w-4 animate-spin text-teal-600" />
                  Mencari chunk relevan & menyusun jawaban...
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}
      </div>

      {/* Input Form */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-200 bg-white px-4 py-3"
      >
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <div className="relative flex-1">
            <textarea
              rows={1}
              maxLength={1000}
              disabled={!activeDoc || asking}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSubmit();
                }
              }}
              placeholder={
                activeDoc
                  ? "Tulis pertanyaan (min. 2 karakter)... Enter untuk kirim"
                  : "Pilih dokumen dulu..."
              }
              className="max-h-32 w-full resize-none rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 outline-none transition focus:border-teal-500 focus:bg-white focus:ring-2 focus:ring-teal-500/20 disabled:cursor-not-allowed disabled:opacity-60"
            />
          </div>
          <button
            type="submit"
            disabled={!activeDoc || asking || input.trim().length < 2}
            className="inline-flex h-10 shrink-0 items-center justify-center gap-1.5 rounded-xl bg-teal-600 px-4 text-sm font-semibold text-white transition hover:bg-teal-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {asking ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
            <span className="hidden sm:inline">Kirim</span>
          </button>
        </div>
      </form>
    </section>
  );
}
