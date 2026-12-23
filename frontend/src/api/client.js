const API_BASE = "";

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return response.json();
}

export function fetchUniverse() {
  return requestJson("/api/v1/universe");
}

export function fetchHealth() {
  return requestJson("/health");
}

export function fetchOverview(params) {
  return requestJson("/api/v1/dashboard/overview", {
    method: "POST",
    body: JSON.stringify(params)
  });
}

export function fetchFactors(params) {
  return requestJson("/api/v1/dashboard/factors", {
    method: "POST",
    body: JSON.stringify(params)
  });
}

export function fetchPortfolioLab(params) {
  return requestJson("/api/v1/dashboard/portfolio", {
    method: "POST",
    body: JSON.stringify(params)
  });
}

export function fetchRiskDerivatives(params) {
  return requestJson("/api/v1/dashboard/risk-derivatives", {
    method: "POST",
    body: JSON.stringify(params)
  });
}

export function fetchStockLab(params) {
  return requestJson("/api/v1/dashboard/stock-lab", {
    method: "POST",
    body: JSON.stringify(params)
  });
}

export function fetchTradeDesk(params) {
  return requestJson("/api/v1/dashboard/trade-desk", {
    method: "POST",
    body: JSON.stringify(params)
  });
}

export async function downloadFactSheetPdf(params) {
  const response = await fetch(`${API_BASE}/api/v1/report/factsheet-pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params)
  });
  if (!response.ok) {
    throw new Error(`PDF export failed (${response.status})`);
  }
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `nse_quantpulse_${params.primary_strategy}_factsheet.pdf`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}
