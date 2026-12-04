import { useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import Results from './Results.jsx'

const MODES = [['full', 'Full survey'], ['combined', 'Cracks + potholes'], ['crack', 'Cracks'], ['pothole', 'Potholes'], ['assets', 'Road assets']]
const PRESET_LABEL = {
  'closeup_0.5m': 'Close-up straight down, about 0.5 m above road',
  'topdown_1.2m': 'Top-down photo, camera 1.2 m above road',
  handheld_phone: 'Phone held at standing height, tilted down',
  dashcam: 'Dashcam, 1.3 m high, looking ahead',
  drone_5m: 'Drone, straight down from 5 m',
}

export default function Inspect({ health, openId }) {
  const [mode, setMode] = useState('full')
  const [preset, setPreset] = useState('handheld_phone')
  const [cal, setCal] = useState({ cm_per_px: '', height_m: '', pitch_deg: '', hfov_deg: '' })
  const [loc, setLoc] = useState({ road_name: '', lat: '', lon: '' })
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [over, setOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [job, setJob] = useState(null)
  const [error, setError] = useState(null)
  const [report, setReport] = useState(null)
  const inputRef = useRef()

  useEffect(() => {
    if (!openId) return
    api.analysis(openId).then((a) => {
      if (a.report) setReport({ ...a.report, analysis_id: a.id })
      else setError(a.error ? `This analysis failed: ${a.error.split('\n')[0]}` : 'This analysis has no result yet.')
    }).catch((e) => setError(e.message))
  }, [openId])

  const pick = (f) => {
    if (!f) return
    setFile(f); setReport(null); setError(null); setJob(null)
    setPreview({ url: URL.createObjectURL(f), video: f.type.startsWith('video') })
    if (f.type.startsWith('video') && preset !== 'dashcam') setPreset('dashcam')
  }

  const poll = (id) => {
    api.job(id).then((s) => {
      setJob(s)
      if (s.status === 'completed') { setReport({ ...s.result, analysis_id: id }); setBusy(false) }
      else if (s.status === 'failed') { setError(`Video processing failed: ${s.error}`); setBusy(false) }
      else setTimeout(() => poll(id), 1500)
    }).catch((e) => { setError(e.message); setBusy(false) })
  }

  const run = async () => {
    if (!file) return
    setBusy(true); setError(null); setReport(null); setJob(null)
    try {
      const r = await api.detect(mode, file, { preset, ...cal, ...loc })
      if (r.job_id) { setJob({ status: 'queued', progress: 0, message: 'Queued' }); poll(r.job_id) }
      else { setReport(r); setBusy(false) }
    } catch (e) { setError(e.message); setBusy(false) }
  }

  const notReady = health?.status !== 'ok'

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Inspect a road</h1>
          <p>Upload a photo or a drive video. Cracks are measured for width, length and type, potholes for area, depth and volume, and signs, lights, guardrails and crossings are checked for damage. Fog and poor visibility are detected and cleared before analysis.</p>
        </div>
      </div>

      <section className="panel inspect-form" aria-label="New inspection">
        <div
          className={`drop ${over ? 'over' : ''}`} role="button" tabIndex={0}
          onClick={() => inputRef.current.click()} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && inputRef.current.click()}
          onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files[0]) }}
        >
          {preview ? (preview.video ? <video src={preview.url} muted /> : <img src={preview.url} alt="Selected road" />) : null}
          {file ? <span className="file">{file.name}, {(file.size / 1e6).toFixed(1)} MB</span>
            : <><strong>Drop a road photo or video</strong><span>or click to choose a file. JPG, PNG, MP4, MOV, AVI.</span></>}
          <input ref={inputRef} type="file" hidden accept="image/*,video/*" onChange={(e) => pick(e.target.files[0])} />
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="field">
            <span>Look for</span>
            <div className="seg" role="group" aria-label="Detection mode">
              {MODES.map(([k, l]) => <button key={k} aria-pressed={mode === k} onClick={() => setMode(k)}>{l}</button>)}
            </div>
          </div>
          <label className="field">
            <span>How was it captured?</span>
            <select value={preset} onChange={(e) => setPreset(e.target.value)}>
              {Object.entries(PRESET_LABEL).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select>
            <small>Used to convert pixels to centimetres. Far-away road is corrected for perspective.</small>
          </label>
          <details>
            <summary>Calibration and location</summary>
            <div className="grid-4">
              <label className="field"><span>cm per pixel</span><input type="number" step="0.001" placeholder="auto" value={cal.cm_per_px} onChange={(e) => setCal({ ...cal, cm_per_px: e.target.value })} /></label>
              <label className="field"><span>Height (m)</span><input type="number" step="0.1" placeholder="preset" value={cal.height_m} onChange={(e) => setCal({ ...cal, height_m: e.target.value })} /></label>
              <label className="field"><span>Tilt down (°)</span><input type="number" step="1" placeholder="preset" value={cal.pitch_deg} onChange={(e) => setCal({ ...cal, pitch_deg: e.target.value })} /></label>
              <label className="field"><span>Field of view (°)</span><input type="number" step="1" placeholder="preset" value={cal.hfov_deg} onChange={(e) => setCal({ ...cal, hfov_deg: e.target.value })} /></label>
            </div>
            <p className="note">If a ruler or coin is in the shot, enter cm per pixel and the camera geometry is ignored.</p>
            <div className="grid-4" style={{ marginTop: 10 }}>
              <label className="field" style={{ gridColumn: 'span 2' }}><span>Road or section</span><input type="text" placeholder="e.g. NH-7, km 112" value={loc.road_name} onChange={(e) => setLoc({ ...loc, road_name: e.target.value })} /></label>
              <label className="field"><span>Latitude</span><input type="number" step="any" placeholder="from photo" value={loc.lat} onChange={(e) => setLoc({ ...loc, lat: e.target.value })} /></label>
              <label className="field"><span>Longitude</span><input type="number" step="any" placeholder="from photo" value={loc.lon} onChange={(e) => setLoc({ ...loc, lon: e.target.value })} /></label>
            </div>
          </details>
          <div className="row">
            <button className="btn" disabled={!file || busy || notReady} onClick={run}>{busy ? 'Analysing…' : 'Analyse'}</button>
            {notReady && <span className="note" style={{ marginTop: 0 }}>{health?.status === 'loading' ? 'Models are still loading.' : 'Start the backend: uvicorn api.main:app --port 8000'}</span>}
          </div>
        </div>
      </section>

      {job && job.status !== 'completed' && (
        <div className="progress" aria-live="polite">
          <div className="bar"><i style={{ width: `${Math.round((job.progress || 0) * 100)}%` }} /></div>
          <p>{job.status === 'queued' ? 'Waiting for the video worker' : `Processing video: ${job.message}`} ({Math.round((job.progress || 0) * 100)}%). Defects are confirmed only after they stay in view for about a second.</p>
        </div>
      )}
      {error && <div className="error" role="alert">{error}</div>}

      {report && <><div className="lane" aria-hidden="true" /><Results report={report} /></>}
    </>
  )
}
