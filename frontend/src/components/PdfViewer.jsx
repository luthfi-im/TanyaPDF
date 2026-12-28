import React, { useEffect, useState } from "react";
import { AlertCircle, ExternalLink, FileText, Loader2, X } from "lucide-react";
import { buildPdfUrl } from "../lib/api";

export default function PdfViewer({ doc, page, nonce, onClose }) {
  const rawUrl = doc ? buildPdfUrl(doc.file_url) : "";
  const viewerUrl = doc ? buildPdfUrl(doc.file_url, page) : "";

  const [blobUrl, setBlobUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!doc || !rawUrl) {
      setBlobUrl("");
      setLoading(false);
      setError("");
      return undefined;
    }

    const controller = new AbortController();
    let objectUrl = "";

    async function loadPdf() {
      setLoading(true);
      setError("");
      setBlobUrl("");

      try {
        const res = await fetch(rawUrl, { signal: controller.signal });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} ${res.statusText}`);
        }

        const contentType = res.headers.get("content-type") || "";
        const buffer = await res.arrayBuffer();
        if (controller.signal.aborted) return;

        const signature = new TextDecoder().decode(buffer.slice(0, 64));
        if (!signature.includes("%PDF-")) {
          throw new Error(
            `Respons server bukan file PDF valid (content-type: ${contentType || "kosong"}).`
          );
        }

        const pdfBlob = new Blob([buffer], { type: "application/pdf" });
        objectUrl = URL.createObjectURL(pdfBlob);
        setBlobUrl(objectUrl);
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Gagal memuat file PDF.");
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    loadPdf();

    return () => {
      controller.abort();
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [doc?.doc_id, rawUrl]);

  if (!doc) return null;

  const iframeSrc = blobUrl ? `${blobUrl}#page=${Number(page) || 1}` : "";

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

      {loading ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-2 bg-slate-100 p-6 text-xs font-medium text-slate-600">
          <Loader2 className="h-6 w-6 animate-spin text-teal-600" />
          Memuat pratinjau PDF...
        </div>
      ) : error ? (
        <div className="flex flex-1 flex-col items-center justify-center bg-slate-100 p-6 text-center">
          <div className="max-w-sm rounded-2xl border border-rose-200 bg-rose-50 p-4 text-rose-800">
            <AlertCircle className="mx-auto h-6 w-6 text-rose-600" />
            <p className="mt-2 text-sm font-semibold">Gagal memuat pratinjau PDF</p>
            <p className="mt-1 text-xs text-rose-700">{error}</p>
            <a
              href={viewerUrl || rawUrl}
              target="_blank"
              rel="noreferrer"
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-700"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              Buka di Tab Baru
            </a>
          </div>
        </div>
      ) : blobUrl ? (
        <iframe
          key={`${doc.doc_id}-${page || 1}-${nonce}`}
          src={iframeSrc}
          title={doc.title || doc.filename}
          className="w-full flex-1 border-0 bg-slate-100"
        />
      ) : null}

      <div className="border-t border-slate-200 bg-slate-50 px-3 py-1.5 text-[11px] text-slate-500">
        Jika pratinjau PDF tidak tampil atau otomatis terunduh, klik <b>Tab Baru</b>.
      </div>
    </aside>
  );
}
