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
