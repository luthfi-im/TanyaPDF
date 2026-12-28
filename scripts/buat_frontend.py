from pathlib import Path

BASE = Path("frontend")

def write(rel_path: str, content: str) -> None:
    target = BASE / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content.lstrip("\n"), encoding="utf-8", newline="\n")

write(".gitignore", r"""
node_modules
dist
.env.local
.env.*.local
*.log
""")

write(".env.example", r"""
VITE_API_BASE_URL=https://lumynix05-tanyapdf-api.hf.space
""")

write(".env.local", r"""
VITE_API_BASE_URL=https://lumynix05-tanyapdf-api.hf.space
""")

write("vercel.json", r"""
{
  "rewrites": [
    { "source": "/(.*)", "destination": "/index.html" }
  ]
}
""")

write("package.json", r"""
{
  "name": "tanyapdf-frontend",
  "private": true,
  "version": "1.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "lucide-react": "^0.460.0",
    "react": "^18.3.1",
    "react-dom": "^18.3.1"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.3.4",
    "autoprefixer": "^10.4.20",
    "postcss": "^8.4.49",
    "tailwindcss": "^3.4.17",
    "vite": "^6.0.0"
  }
}
""")

write("vite.config.js", r"""
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
  },
});
""")

write("postcss.config.js", r"""
export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
};
""")

write("tailwind.config.js", r"""
/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
      },
    },
  },
  plugins: [],
};
""")

write("index.html", r"""
<!doctype html>
<html lang="id">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>TanyaPDF — Asisten Tanya Jawab Dokumen (Hybrid RAG)</title>
  </head>
  <body class="bg-slate-50 text-slate-900 antialiased">
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
""")

write("src/index.css", r"""
@tailwind base;
@tailwind components;
@tailwind utilities;

@layer base {
  html,
  body,
  #root {
    height: 100%;
  }
}
""")

write("src/main.jsx", r"""
import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
""")

write("src/lib/api.js", r"""
const RAW_BASE =
  import.meta.env.VITE_API_BASE_URL || "https://lumynix05-tanyapdf-api.hf.space";

export const API_BASE = RAW_BASE.replace(/\/+$/, "");

async function parseError(res) {
  let message = `HTTP ${res.status} ${res.statusText}`;
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") {
      message = data.detail;
    } else if (Array.isArray(data?.detail)) {
      message = data.detail
        .map((item) => item?.msg || JSON.stringify(item))
        .join(" | ");
    }
  } catch {
    // Biarkan fallback status HTTP bila respons bukan JSON
  }
  return new Error(message);
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function getDocuments() {
  const res = await fetch(`${API_BASE}/api/documents`);
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/api/documents`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function deleteDocument(docId) {
  const res = await fetch(
    `${API_BASE}/api/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" }
  );
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function askDocument({ docId, question, topK = 5 }) {
  const res = await fetch(`${API_BASE}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      doc_id: docId,
      question,
      top_k: topK,
    }),
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export function buildPdfUrl(fileUrl, page = null) {
  if (!fileUrl) return "";
  const full = fileUrl.startsWith("http")
    ? fileUrl
    : `${API_BASE}${fileUrl.startsWith("/") ? "" : "/"}${fileUrl}`;
  if (page && Number(page) >= 1) {
    return `${full}#page=${Number(page)}`;
  }
  return full;
}
""")

write("src/components/Sidebar.jsx", r"""
import React, { useRef, useState } from "react";
import {
  BookOpen,
  FileText,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from "lucide-react";

function DocItem({ doc, active, onSelect, onDelete, deletingId }) {
  const isBusy = deletingId === doc.doc_id;
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => onSelect(doc)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelect(doc);
        }
      }}
      className={`group relative rounded-xl border p-3 text-left transition cursor-pointer ${
        active
          ? "border-teal-500 bg-teal-50/80 shadow-sm"
          : "border-slate-200 bg-white hover:border-teal-300 hover:bg-slate-50"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-start gap-2.5">
          <div
            className={`mt-0.5 rounded-lg p-1.5 ${
              active
                ? "bg-teal-600 text-white"
                : "bg-slate-100 text-slate-500 group-hover:bg-teal-100 group-hover:text-teal-700"
            }`}
          >
            <FileText className="h-4 w-4" />
          </div>
          <div className="min-w-0 flex-1">
            <p
              className={`line-clamp-2 text-sm font-semibold leading-snug ${
                active ? "text-teal-950" : "text-slate-800"
              }`}
            >
              {doc.title || doc.filename}
            </p>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]">
              {doc.matkul && (
                <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">
                  {doc.matkul}
                </span>
              )}
              {doc.language && (
                <span className="rounded-md bg-blue-50 px-1.5 py-0.5 font-medium text-blue-700">
                  {doc.language}
                </span>
              )}
            </div>
            <p className="mt-1.5 text-[11px] text-slate-500">
              {doc.total_pages ?? "-"} hal · {doc.total_chunks ?? "-"} chunk
            </p>
          </div>
        </div>

        {!doc.is_sample && onDelete && (
          <button
            type="button"
            disabled={isBusy}
            onClick={(e) => {
              e.stopPropagation();
              onDelete(doc);
            }}
            title="Hapus dokumen"
            className="rounded-lg p-1 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50"
          >
            {isBusy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Trash2 className="h-4 w-4" />
            )}
          </button>
        )}
      </div>
    </div>
  );
}

export default function Sidebar({
  health,
  healthError,
  loadingDocs,
  samples,
  uploads,
  activeDocId,
  uploading,
  deletingId,
  onSelectDoc,
  onUploadFile,
  onDeleteDoc,
  onRefresh,
  onCloseMobile,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFilePicked = (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      alert("Hanya file berformat .pdf yang didukung.");
      return;
    }
    onUploadFile(file);
  };

  const isHealthy = Boolean(health?.status === "ok" && health?.embedder_loaded);

  return (
    <aside className="flex h-full w-full flex-col border-r border-slate-200 bg-white">
      {/* Header Brand */}
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-600 text-white shadow-sm">
            <BookOpen className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold leading-tight text-slate-900">
              TanyaPDF
            </h1>
            <p className="text-[11px] font-medium text-slate-500">
              Hybrid RAG · BM25 + E5 + Gemini
            </p>
          </div>
        </div>
        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 lg:hidden"
            aria-label="Tutup sidebar"
          >
            <X className="h-5 w-5" />
          </button>
        )}
      </div>

      {/* Status Backend */}
      <div className="border-b border-slate-100 px-4 py-2.5">
        <div className="flex items-center justify-between rounded-lg bg-slate-50 px-2.5 py-2 text-xs">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                isHealthy
                  ? "bg-emerald-500"
                  : healthError
                  ? "bg-rose-500"
                  : "bg-amber-400 animate-pulse"
              }`}
            />
            <div className="min-w-0">
              <p className="truncate font-semibold text-slate-700">
                {isHealthy
                  ? "API Siap"
                  : healthError
                  ? "API Bermasalah"
                  : "Menghubungkan..."}
              </p>
              <p className="truncate text-[10px] text-slate-500">
                {health?.llm_model || "HF Space"}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            title="Muat ulang status & dokumen"
            className="rounded-md p-1 text-slate-500 transition hover:bg-slate-200 hover:text-slate-800"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingDocs ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {/* Upload Dropzone */}
      <div className="px-4 pt-3 pb-2">
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          className="hidden"
          onChange={(e) => {
            handleFilePicked(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFilePicked(e.dataTransfer.files?.[0]);
          }}
          onClick={() => !uploading && inputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-3 py-3 text-center transition ${
            dragging
              ? "border-teal-500 bg-teal-50"
              : "border-slate-200 bg-slate-50/70 hover:border-teal-400 hover:bg-teal-50/40"
          }`}
        >
          {uploading ? (
            <>
              <Loader2 className="h-5 w-5 animate-spin text-teal-600" />
              <p className="mt-1.5 text-xs font-semibold text-teal-800">
                Memproses & mengindeks PDF...
              </p>
            </>
          ) : (
            <>
              <Upload className="h-5 w-5 text-teal-600" />
              <p className="mt-1 text-xs font-semibold text-slate-700">
                Unggah PDF Baru
              </p>
              <p className="text-[11px] text-slate-500">
                Klik atau seret file .pdf ke sini
              </p>
            </>
          )}
        </div>
      </div>

      {/* Daftar Dokumen */}
      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-5">
        <div>
          <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
            Dokumen Contoh ({samples.length})
          </p>
          {loadingDocs && samples.length === 0 ? (
            <div className="flex items-center gap-2 rounded-xl border border-slate-200 p-3 text-xs text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin text-teal-600" />
              Memuat daftar dokumen...
            </div>
          ) : (
            <div className="space-y-2">
              {samples.map((doc) => (
                <DocItem
                  key={doc.doc_id}
                  doc={doc}
                  active={doc.doc_id === activeDocId}
                  onSelect={onSelectDoc}
                />
              ))}
            </div>
          )}
        </div>

        <div>
          <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
            Dokumen Unggahan ({uploads.length})
          </p>
          {uploads.length === 0 ? (
            <p className="rounded-xl border border-dashed border-slate-200 px-3 py-3 text-center text-xs text-slate-400">
              Belum ada PDF unggahan.
            </p>
          ) : (
            <div className="space-y-2">
              {uploads.map((doc) => (
                <DocItem
                  key={doc.doc_id}
                  doc={doc}
                  active={doc.doc_id === activeDocId}
                  onSelect={onSelectDoc}
                  onDelete={onDeleteDoc}
                  deletingId={deletingId}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
""")

write("src/components/ChatPanel.jsx", r"""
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
""")

write("src/components/PdfViewer.jsx", r"""
import React from "react";
import { ExternalLink, FileText, X } from "lucide-react";
import { buildPdfUrl } from "../lib/api";

export default function PdfViewer({ doc, page, nonce, onClose }) {
  if (!doc) return null;

  const rawUrl = buildPdfUrl(doc.file_url);
  const viewerUrl = buildPdfUrl(doc.file_url, page);

  return (
    <aside className="flex h-full w-full flex-col border-l border-slate-200 bg-white">
      <div className="flex items-center justify-between gap-2 border-b border-slate-200 px-3 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <FileText className="h-4 w-4 shrink-0 text-teal-600" />
          <p className="truncate text-xs font-semibold text-slate-800">
            {doc.filename || doc.title}
          </p>
          {page && (
            <span className="shrink-0 rounded-md bg-teal-50 px-1.5 py-0.5 text-[11px] font-bold text-teal-700">
              Hal. {page}
            </span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <a
            href={viewerUrl || rawUrl}
            target="_blank"
            rel="noreferrer"
            title="Buka PDF di tab baru"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-600 transition hover:bg-slate-100"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Tab Baru</span>
          </a>
          <button
            type="button"
            onClick={onClose}
            title="Tutup panel PDF"
            className="rounded-lg p-1 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      <iframe
        key={`${doc.doc_id}-${page || 1}-${nonce}`}
        src={viewerUrl}
        title={doc.title || doc.filename}
        className="w-full flex-1 border-0 bg-slate-100"
      />

      <div className="border-t border-slate-200 bg-slate-50 px-3 py-1.5 text-[11px] text-slate-500">
        Jika pratinjau PDF tidak tampil atau otomatis terunduh, klik <b>Tab Baru</b>.
      </div>
    </aside>
  );
}
""")

write("src/App.jsx", r"""
import React, { useCallback, useEffect, useState } from "react";
import Sidebar from "./components/Sidebar";
import ChatPanel from "./components/ChatPanel";
import PdfViewer from "./components/PdfViewer";
import {
  askDocument,
  deleteDocument,
  getDocuments,
  getHealth,
  uploadDocument,
} from "./lib/api";

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [samples, setSamples] = useState([]);
  const [uploads, setUploads] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(true);

  const [activeDocId, setActiveDocId] = useState(null);
  const [messagesByDoc, setMessagesByDoc] = useState({});
  const [asking, setAsking] = useState(false);
  const [topK, setTopK] = useState(5);

  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [banner, setBanner] = useState(null);

  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [showPdf, setShowPdf] = useState(
    () => typeof window !== "undefined" && window.innerWidth >= 1280
  );
  const [viewerPage, setViewerPage] = useState(1);
  const [viewerNonce, setViewerNonce] = useState(0);

  const allDocs = [...samples, ...uploads];
  const activeDoc = allDocs.find((d) => d.doc_id === activeDocId) || null;
  const activeMessages = activeDocId ? messagesByDoc[activeDocId] || [] : [];

  const showToast = useCallback((type, text) => {
    setBanner({ type, text });
    window.setTimeout(() => {
      setBanner((prev) => (prev?.text === text ? null : prev));
    }, 4500);
  }, []);

  const loadInitial = useCallback(async () => {
    setLoadingDocs(true);
    setHealthError("");
    try {
      const [healthRes, docsRes] = await Promise.all([
        getHealth().catch((err) => {
          setHealthError(err.message);
          return null;
        }),
        getDocuments(),
      ]);
      if (healthRes) setHealth(healthRes);
      const nextSamples = Array.isArray(docsRes?.samples) ? docsRes.samples : [];
      const nextUploads = Array.isArray(docsRes?.uploads) ? docsRes.uploads : [];
      setSamples(nextSamples);
      setUploads(nextUploads);
      setActiveDocId((prev) => {
        const exists = [...nextSamples, ...nextUploads].some((d) => d.doc_id === prev);
        if (exists) return prev;
        return nextSamples[0]?.doc_id || nextUploads[0]?.doc_id || null;
      });
    } catch (err) {
      showToast("error", `Gagal memuat dokumen: ${err.message}`);
    } finally {
      setLoadingDocs(false);
    }
  }, [showToast]);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  const handleSelectDoc = (doc) => {
    setActiveDocId(doc.doc_id);
    setViewerPage(1);
    setViewerNonce((n) => n + 1);
    setMobileSidebarOpen(false);
  };

  const handleUploadFile = async (file) => {
    setUploading(true);
    try {
      const created = await uploadDocument(file);
      const docsRes = await getDocuments();
      const nextSamples = Array.isArray(docsRes?.samples) ? docsRes.samples : [];
      const nextUploads = Array.isArray(docsRes?.uploads) ? docsRes.uploads : [];
      setSamples(nextSamples);
      setUploads(nextUploads);

      const newId =
        created?.doc_id || nextUploads[nextUploads.length - 1]?.doc_id || null;
      if (newId) {
        setActiveDocId(newId);
        setViewerPage(1);
        setViewerNonce((n) => n + 1);
      }
      setMobileSidebarOpen(false);
      showToast("success", `Berhasil mengindeks "${file.name}".`);
    } catch (err) {
      showToast("error", `Gagal mengunggah PDF: ${err.message}`);
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (doc) => {
    if (!window.confirm(`Hapus "${doc.title || doc.filename}" dari server?`)) {
      return;
    }
    setDeletingId(doc.doc_id);
    try {
      await deleteDocument(doc.doc_id);
      const docsRes = await getDocuments();
      const nextSamples = Array.isArray(docsRes?.samples) ? docsRes.samples : [];
      const nextUploads = Array.isArray(docsRes?.uploads) ? docsRes.uploads : [];
      setSamples(nextSamples);
      setUploads(nextUploads);
      setMessagesByDoc((prev) => {
        const copy = { ...prev };
        delete copy[doc.doc_id];
        return copy;
      });
      if (activeDocId === doc.doc_id) {
        setActiveDocId(nextSamples[0]?.doc_id || nextUploads[0]?.doc_id || null);
      }
      showToast("success", `Dokumen "${doc.filename || doc.title}" dihapus.`);
    } catch (err) {
      showToast("error", `Gagal menghapus dokumen: ${err.message}`);
    } finally {
      setDeletingId(null);
    }
  };

  const handleAsk = async (question) => {
    if (!activeDoc || asking) return;
    const docId = activeDoc.doc_id;
    const userMsg = {
      id: `u-${Date.now()}`,
      role: "user",
      text: question,
    };

    setMessagesByDoc((prev) => ({
      ...prev,
      [docId]: [...(prev[docId] || []), userMsg],
    }));
    setAsking(true);

    try {
      const data = await askDocument({ docId, question, topK });
      const botMsg = {
        id: `a-${Date.now()}`,
        role: "assistant",
        data,
      };
      setMessagesByDoc((prev) => ({
        ...prev,
        [docId]: [...(prev[docId] || []), botMsg],
      }));
    } catch (err) {
      const errMsg = {
        id: `e-${Date.now()}`,
        role: "assistant",
        error: err.message,
      };
      setMessagesByDoc((prev) => ({
        ...prev,
        [docId]: [...(prev[docId] || []), errMsg],
      }));
    } finally {
      setAsking(false);
    }
  };

  const handleJumpToPage = (page) => {
    setViewerPage(page);
    setViewerNonce((n) => n + 1);
    setShowPdf(true);
  };

  const handleClearChat = () => {
    if (!activeDocId) return;
    setMessagesByDoc((prev) => ({ ...prev, [activeDocId]: [] }));
  };

  return (
    <div className="relative flex h-screen w-full overflow-hidden bg-slate-100">
      {/* Notifikasi Singkat */}
      {banner && (
        <div
          className={`fixed left-1/2 top-4 z-50 -translate-x-1/2 rounded-xl border px-4 py-2 text-xs font-semibold shadow-lg ${
            banner.type === "error"
              ? "border-rose-200 bg-rose-50 text-rose-800"
              : "border-emerald-200 bg-emerald-50 text-emerald-800"
          }`}
        >
          {banner.text}
        </div>
      )}

      {/* Sidebar Desktop */}
      <div className="hidden h-full w-72 shrink-0 lg:block">
        <Sidebar
          health={health}
          healthError={healthError}
          loadingDocs={loadingDocs}
          samples={samples}
          uploads={uploads}
          activeDocId={activeDocId}
          uploading={uploading}
          deletingId={deletingId}
          onSelectDoc={handleSelectDoc}
          onUploadFile={handleUploadFile}
          onDeleteDoc={handleDeleteDoc}
          onRefresh={loadInitial}
        />
      </div>

      {/* Sidebar Drawer Mobile */}
      {mobileSidebarOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileSidebarOpen(false)}
          />
          <div className="relative z-10 h-full w-72 max-w-[85vw]">
            <Sidebar
              health={health}
              healthError={healthError}
              loadingDocs={loadingDocs}
              samples={samples}
              uploads={uploads}
              activeDocId={activeDocId}
              uploading={uploading}
              deletingId={deletingId}
              onSelectDoc={handleSelectDoc}
              onUploadFile={handleUploadFile}
              onDeleteDoc={handleDeleteDoc}
              onRefresh={loadInitial}
              onCloseMobile={() => setMobileSidebarOpen(false)}
            />
          </div>
        </div>
      )}

      {/* Area Chat */}
      <ChatPanel
        activeDoc={activeDoc}
        messages={activeMessages}
        asking={asking}
        topK={topK}
        onChangeTopK={setTopK}
        onAsk={handleAsk}
        onClearChat={handleClearChat}
        onJumpToPage={handleJumpToPage}
        onOpenSidebar={() => setMobileSidebarOpen(true)}
        showPdf={showPdf}
        onTogglePdf={() => setShowPdf((v) => !v)}
      />

      {/* Panel PDF Desktop */}
      {showPdf && activeDoc && (
        <div className="hidden h-full w-[42%] max-w-[640px] shrink-0 xl:block">
          <PdfViewer
            doc={activeDoc}
            page={viewerPage}
            nonce={viewerNonce}
            onClose={() => setShowPdf(false)}
          />
        </div>
      )}

      {/* Panel PDF Overlay untuk Layar < xl */}
      {showPdf && activeDoc && (
        <div className="fixed inset-0 z-40 flex justify-end bg-slate-900/40 xl:hidden">
          <div className="h-full w-full max-w-2xl">
            <PdfViewer
              doc={activeDoc}
              page={viewerPage}
              nonce={viewerNonce}
              onClose={() => setShowPdf(false)}
            />
          </div>
        </div>
      )}
    </div>
  );
}
""")

print(f"Frontend berhasil dibuat di: {BASE.resolve()}")
