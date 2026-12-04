const BASE = import.meta.env.VITE_API_BASE || ''

async function j(res) {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try { const b = await res.json(); msg = b.detail || msg } catch { /* not json */ }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
  }
  return res.json()
}

export const api = {
  health: () => fetch(`${BASE}/api/health`).then(j),
  config: () => fetch(`${BASE}/api/config`).then(j),
  detect: (mode, file, opts = {}) => {
    const fd = new FormData()
    fd.append('file', file)
    Object.entries(opts).forEach(([k, v]) => { if (v !== '' && v !== null && v !== undefined) fd.append(k, v) })
    return fetch(`${BASE}/api/detect/${mode}`, { method: 'POST', body: fd }).then(j)
  },
  job: (id) => fetch(`${BASE}/api/jobs/${id}`).then(j),
  analyses: () => fetch(`${BASE}/api/analyses`).then(j),
  analysis: (id) => fetch(`${BASE}/api/analyses/${id}`).then(j),
  remove: (id) => fetch(`${BASE}/api/analyses/${id}`, { method: 'DELETE' }).then(j),
  stats: () => fetch(`${BASE}/api/stats`).then(j),
  defects: () => fetch(`${BASE}/api/defects`).then(j),
  file: (id, path) => `${BASE}/files/${id}/${path}`,
  csv: (id) => `${BASE}/api/analyses/${id}/csv`,
  sheet: (id) => `${BASE}/api/analyses/${id}/report.html`,
}

export const SEV = { low: '#E8A33D', moderate: '#E3702B', high: '#D2372C', 'n/a': '#2E7BC4' }
export const fmt = (v, d = 1) => (v === null || v === undefined || v === '' || Number.isNaN(v) ? '–' : Number(v).toFixed(d))
