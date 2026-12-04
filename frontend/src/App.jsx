import { useEffect, useState } from 'react'
import { api } from './api.js'
import Inspect from './Inspect.jsx'
import History from './History.jsx'
import Analytics from './Analytics.jsx'

const PAGES = [['inspect', 'Inspect'], ['history', 'History'], ['analytics', 'Analytics']]

export default function App() {
  const [page, setPage] = useState('inspect')
  const [health, setHealth] = useState(null)
  const [openId, setOpenId] = useState(null)

  useEffect(() => {
    let t
    const poll = () => api.health().then((h) => { setHealth(h); if (h.status === 'loading') t = setTimeout(poll, 2000) })
      .catch(() => { setHealth({ status: 'error', error: 'API not reachable on :8000' }); t = setTimeout(poll, 4000) })
    poll()
    return () => clearTimeout(t)
  }, [])

  const openAnalysis = (id) => { setOpenId(id); setPage('inspect') }

  return (
    <div className="shell">
      <aside className="rail">
        <div className="brand"><span className="dash" aria-hidden="true" />RoadScan</div>
        <nav aria-label="Main">
          {PAGES.map(([k, label]) => (
            <button key={k} aria-current={page === k ? 'page' : undefined} onClick={() => { setPage(k); if (k === 'inspect') setOpenId(null) }}>{label}</button>
          ))}
        </nav>
        <div className="status">
          <p><span className={`dot ${health?.status || ''}`} />{health?.status === 'ok' ? 'Models ready' : health?.status === 'loading' ? 'Loading models' : 'Backend offline'}</p>
          {health?.status === 'ok' && <p>Running on <b>{health.device}</b></p>}
          {health?.status === 'ok' && <p>Depth: <b>{health.depth_backend}</b></p>}
          {health?.status === 'ok' && health.asset_model && <p>Assets: <b>{health.asset_model.replace('.pt', '')}</b></p>}
        </div>
      </aside>
      <main>
        {page === 'inspect' && <Inspect health={health} openId={openId} />}
        {page === 'history' && <History onOpen={openAnalysis} />}
        {page === 'analytics' && <Analytics />}
      </main>
    </div>
  )
}
