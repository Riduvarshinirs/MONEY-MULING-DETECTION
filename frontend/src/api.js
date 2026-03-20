const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export async function analyzeCsvDetailed(file, params) {
  const form = new FormData();
  form.append("file", file);

  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== "" && v !== null && v !== undefined) {
      qs.set(k, String(v));
    }
  });

  const res = await fetch(`${API_BASE}/analyze-detailed?${qs.toString()}`, {
    method: "POST",
    body: form,
  });

  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || "Analysis failed");
  }

  return data;
}
