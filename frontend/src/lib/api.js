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
