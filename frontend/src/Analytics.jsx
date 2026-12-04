import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmt, SEV } from './api.js'

const hist = (vals, edges) => edges.slice(0, -1).map((lo, i) => ({
  bin: i === edges.length - 2 ? `${lo}+` : `${lo}–${edges[i + 1]}`,
  n: vals.filter((v) => v >= lo && (i === edges.length - 2 || v < edges[i + 1])).length,
}))

const AX = { tick: { fontSize: 12, fill: '#5F6A70' } }

export default function Analytics() {
  const [s, setS] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { api.stats().then(setS).catch((e) => setError(e.message)) }, [])
  if (error) return <div className="error" role="alert">{error}</div>
  if (!s) return <p className="note">Loading…</p>

  const sev = ['low', 'moderate', 'high'].map((k) => ({ k, n: s.by_severity[k] || 0 }))
  const types = Object.entries(s.crack_types).map(([k, n]) => ({ k, n })).sort((a, b) => b.n - a.n)
  const ASSET = { signboard: 'Signboards', traffic_light: 'Traffic lights', streetlight: 'Streetlights', guardrail: 'Guardrails',
    crosswalk: 'Crosswalks', manhole: 'Manholes', speed_bump: 'Speed bumps' }
  const inventory = Object.entries(s.asset_inventory || {}).map(([k, v]) => ({ k: ASSET[k] || k, ...v }))
  const trend = s.trend.map((t, i) => ({ i: i + 1, score: t.score, name: t.name }))
  const widths = hist(s.widths_mm, [0, 3, 6, 10, 19, 30, 40])
  const depths = hist(s.depths_cm, [0, 1.3, 2.5, 5, 7.5, 10, 15])

  return (
    <>
      <div className="page-head">
        <div><h1>Network analytics</h1><p>All completed inspections combined. Severity follows ASTM D6433 for potholes and FHWA LTPP crack-width limits.</p></div>
      </div>
      {s.analyses === 0 ? <div className="empty panel"><strong>No data yet</strong>Analytics fill in after your first inspection.</div> : (
        <>
          <dl className="kpis">
            <div><dt>Inspections</dt><dd>{s.analyses}</dd></div>
            <div><dt>Defects found</dt><dd>{s.defects}</dd></div>
            <div><dt>Average health</dt><dd>{fmt(s.avg_health, 0)}<small>/100</small></dd></div>
            <div><dt>Crack length</dt><dd>{fmt(s.total_crack_length_m, 1)}<small>m</small></dd></div>
            <div><dt>Road assets</dt><dd>{s.assets}<small>{s.assets_needing_action} to fix</small></dd></div>
          </dl>
          <div className="charts">
            <section className="panel"><h3>Defects by severity</h3>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={sev} margin={{ left: -16 }}><CartesianGrid vertical={false} stroke="#D6DBD8" />
                  <XAxis dataKey="k" {...AX} /><YAxis allowDecimals={false} {...AX} /><Tooltip />
                  <Bar dataKey="n" name="defects">{sev.map((d) => <Cell key={d.k} fill={SEV[d.k]} />)}</Bar></BarChart>
              </ResponsiveContainer></section>
            <section className="panel"><h3>Crack types</h3>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={types} layout="vertical" margin={{ left: 30 }}><CartesianGrid horizontal={false} stroke="#D6DBD8" />
                  <XAxis type="number" allowDecimals={false} {...AX} /><YAxis type="category" dataKey="k" {...AX} /><Tooltip />
                  <Bar dataKey="n" name="cracks" fill="#3A444B" /></BarChart>
              </ResponsiveContainer></section>
            <section className="panel"><h3>Crack width distribution (mm)</h3>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={widths} margin={{ left: -16 }}><CartesianGrid vertical={false} stroke="#D6DBD8" />
                  <XAxis dataKey="bin" {...AX} /><YAxis allowDecimals={false} {...AX} /><Tooltip />
                  <Bar dataKey="n" name="cracks" fill="#E3702B" /></BarChart>
              </ResponsiveContainer></section>
            <section className="panel"><h3>Pothole depth distribution (cm)</h3>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={depths} margin={{ left: -16 }}><CartesianGrid vertical={false} stroke="#D6DBD8" />
                  <XAxis dataKey="bin" {...AX} /><YAxis allowDecimals={false} {...AX} /><Tooltip />
                  <Bar dataKey="n" name="potholes" fill="#D2372C" /></BarChart>
              </ResponsiveContainer></section>
            <section className="panel" style={{ gridColumn: '1 / -1' }}><h3>Road asset inventory by condition</h3>
              {inventory.length === 0 ? <p className="note">Run a full survey or a road-asset inspection to build the inventory.</p> : (
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={inventory} margin={{ left: -16 }}><CartesianGrid vertical={false} stroke="#D6DBD8" />
                  <XAxis dataKey="k" {...AX} /><YAxis allowDecimals={false} {...AX} /><Tooltip />
                  <Bar dataKey="good" stackId="a" fill="#2F8F5B" name="good" />
                  <Bar dataKey="fair" stackId="a" fill="#E8A33D" name="fair: inspect" />
                  <Bar dataKey="poor" stackId="a" fill="#D2372C" name="poor: repair" /></BarChart>
              </ResponsiveContainer>)}
            </section>
            <section className="panel" style={{ gridColumn: '1 / -1' }}><h3>Road health by inspection</h3>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={trend} margin={{ left: -16, right: 10 }}><CartesianGrid vertical={false} stroke="#D6DBD8" />
                  <XAxis dataKey="i" {...AX} /><YAxis domain={[0, 100]} {...AX} />
                  <Tooltip labelFormatter={(i) => trend[i - 1]?.name} />
                  <Line dataKey="score" name="health" stroke="#22292E" strokeWidth={2} dot={{ r: 3, fill: '#F2B705', stroke: '#22292E' }} /></LineChart>
              </ResponsiveContainer></section>
          </div>
        </>
      )}
    </>
  )
}
