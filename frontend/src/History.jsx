import { useEffect, useState } from 'react'
import { api, fmt } from './api.js'

export default function History({ onOpen }) {
  const [rows, setRows] = useState(null)
  const [error, setError] = useState(null)
  const load = () => api.analyses().then(setRows).catch((e) => setError(e.message))
  useEffect(() => { load() }, [])

  const remove = async (e, id) => {
    e.stopPropagation()
    if (!window.confirm('Delete this analysis and its files?')) return
    await api.remove(id)
    load()
  }

  return (
    <>
      <div className="page-head">
        <div><h1>History</h1><p>Every inspection run from this dashboard, the Streamlit app or the Gradio demo.</p></div>
        <button className="btn ghost small" onClick={load}>Refresh</button>
      </div>
      {error && <div className="error" role="alert">{error}</div>}
      {rows && rows.length === 0 && <div className="empty panel"><strong>No inspections yet</strong>Run one from the Inspect page.</div>}
      {rows && rows.length > 0 && (
        <div className="panel table-wrap" style={{ padding: 0 }}>
          <table>
            <thead><tr><th></th><th>File</th><th>When</th><th>Status</th><th className="num">Health</th><th className="num">Cracks</th>
              <th className="num">Potholes</th><th className="num">Assets</th><th>Weather</th><th className="num">Crack m</th><th className="num">Max depth cm</th><th></th></tr></thead>
            <tbody>
              {rows.map((r) => {
                const s = r.summary || {}
                const thumb = r.media_type === 'image' && r.annotated ? api.file(r.id, r.annotated) : null
                return (
                  <tr key={r.id} className="clickable hist-row" onClick={() => r.status === 'completed' && onOpen(r.id)} tabIndex={0}
                    onKeyDown={(e) => e.key === 'Enter' && r.status === 'completed' && onOpen(r.id)}>
                    <td>{thumb ? <img src={thumb} alt="" loading="lazy" /> : <img alt="" />}</td>
                    <td><strong>{r.source_name}</strong><br /><span className="note">{r.road_name || r.media_type}{r.origin && r.origin !== 'api' ? `, via ${r.origin}` : ''}</span></td>
                    <td>{new Date(r.created_at * 1000).toLocaleString()}</td>
                    <td>{r.status === 'processing' ? `${Math.round(r.progress * 100)}%` : r.status}</td>
                    <td className="num">{fmt(s.health_score, 0)}</td>
                    <td className="num">{s.n_cracks ?? '–'}</td>
                    <td className="num">{s.n_potholes ?? '–'}</td>
                    <td className="num">{s.n_assets ?? '–'}</td>
                    <td>{s.weather ? `${s.weather}${s.fog_level && s.fog_level !== 'none' ? `, ${s.fog_level} fog` : ''}` : '–'}</td>
                    <td className="num">{fmt(s.total_crack_length_m, 2)}</td>
                    <td className="num">{fmt(s.max_pothole_depth_cm)}</td>
                    <td><button className="btn ghost small" onClick={(e) => remove(e, r.id)} aria-label={`Delete ${r.source_name}`}>Delete</button></td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </>
  )
}
