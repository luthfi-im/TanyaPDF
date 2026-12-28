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
