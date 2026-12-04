import { Fragment, useState } from 'react'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmt, SEV } from './api.js'

const TYPE_LABEL = { crack: 'Crack', pothole: 'Pothole', joint: 'Joint' }
const COND = { good: '#2F8F5B', fair: '#E8A33D', poor: '#D2372C' }
const IND_LABEL = {
  clip_damage_prob: 'visual damage probability', lean_deg: 'pole lean (°)', plate_rotation_deg: 'plate rotation (°)',
  colour_saturation: 'colour saturation', rust_ratio: 'rust share of surface', deformation: 'rail deformation (rail heights)',
  continuity: 'rail continuity', paint_coverage: 'paint coverage', paint_contrast: 'paint contrast', marking_wear_pct: 'marking wear (%)',
  area_m2: 'area (m²)',
}

function SceneStrip({ sc }) {
  if (!sc) return null
  const fog = sc.fog_level && sc.fog_level !== 'none'
  const cap = (t) => (t ? String(t).charAt(0).toUpperCase() + String(t).slice(1) : '–')
  const items = [
    ['Weather', sc.weather],
    ['Fog', fog ? `${sc.fog_level}${sc.visibility_m ? `, visibility about ${sc.visibility_m} m` : ''}` : 'none'],
    ['Lighting', sc.lighting],
    ['Image quality', sc.image_quality + (sc.issues?.length ? ` (${sc.issues.join(', ')})` : '')],
  ]
  return (
    <div className={`scene ${fog ? 'foggy' : ''}`} role="note" aria-label="Scene conditions">
      {items.map(([k, v]) => <div key={k}><span>{k}</span><b>{cap(v)}</b></div>)}
      {sc.dehazed && <p>Fog was removed from the image before detection{sc.dehazed_frames_pct != null ? ` (${sc.dehazed_frames_pct}% of frames)` : ''}.</p>}
    </div>
  )
}

function AssetTable({ assets, id }) {
  const [open, setOpen] = useState(null)
  return (
    <div className="table-wrap panel" style={{ padding: 0 }}>
      <table>
        <thead><tr><th>ID</th><th>Asset</th><th>Condition</th><th>Findings</th><th className="num">Distance</th><th className="num">Confidence</th><th>Action</th></tr></thead>
        <tbody>
          {assets.map((a) => {
            const m = a.measurements || {}
            const isOpen = open === a.id
            const ind = Object.entries(m).filter(([k, v]) => typeof v === 'number' && !['condition_score', 'distance_m'].includes(k))
            return (
              <Fragment key={a.id}>
                <tr className={`clickable ${isOpen ? 'open' : ''}`} onClick={() => setOpen(isOpen ? null : a.id)} tabIndex={0}
                  onKeyDown={(e) => e.key === 'Enter' && setOpen(isOpen ? null : a.id)} aria-expanded={isOpen}>
                  <td className="idcell">{a.id}</td>
                  <td>{a.label}</td>
                  <td><span className="tag" style={{ background: COND[a.condition], color: a.condition === 'fair' ? '#22292E' : '#fff' }}>{a.condition}</span> <span className="note">{m.condition_score}/100</span></td>
                  <td>{a.damage?.length ? a.damage.join('; ') : <span className="note">none</span>}</td>
                  <td className="num">{m.distance_m != null ? `${fmt(m.distance_m)} m` : '–'}</td>
                  <td className="num">{fmt(a.confidence * 100, 0)}%</td>
                  <td>{a.repair}</td>
                </tr>
                {isOpen && <tr><td colSpan={7}>
                  <div className="detail" style={{ gridTemplateColumns: '200px 1fr' }}>
                    <div>{a.snapshot && <img src={api.file(id, a.snapshot)} alt={`${a.label} ${a.id}`} />}</div>
                    <div className="kv">
                      {ind.map(([k, v]) => <Fragment key={k}><span>{(IND_LABEL[k] || k.replace(/_/g, ' '))}</span><span>{fmt(v, Math.abs(v) < 1 ? 2 : 1)}</span></Fragment>)}
                      <span>assessment confidence</span><span>{m.assessment_confidence}</span>
                    </div>
                  </div>
                </td></tr>}
              </Fragment>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function SeverityBar({ counts }) {
  const total = Object.values(counts || {}).reduce((a, b) => a + b, 0)
  if (!total) return null
  return (
    <>
      <div className="sevbar" role="img" aria-label={`Severity: ${counts.low} low, ${counts.moderate} moderate, ${counts.high} high`}>
        {['low', 'moderate', 'high'].map((s) => counts[s] ? <i key={s} style={{ width: `${(counts[s] / total) * 100}%`, background: SEV[s] }} /> : null)}
      </div>
      <div className="legend">{['low', 'moderate', 'high'].map((s) => <span key={s}><i className="sw" style={{ background: SEV[s] }} />{counts[s] || 0} {s}</span>)}</div>
    </>
  )
}

function Detail({ d, id }) {
  const m = d.measurements || {}
  const isPot = d.type === 'pothole'
  const rows = isPot
    ? [['Area', `${fmt(m.area_m2, 3)} m²`], ['Equivalent diameter', `${fmt(m.equivalent_diameter_cm)} cm`],
       ['Length × width', `${fmt(m.length_cm, 0)} × ${fmt(m.width_cm, 0)} cm`], ['Max depth', m.max_depth_cm != null ? `${fmt(m.max_depth_cm)} cm${m.depth_uncertainty_cm != null ? ` ± ${fmt(m.depth_uncertainty_cm)}` : ''}` : 'not estimated'],
       ['Depth confidence', m.depth_confidence ? `${m.depth_confidence}${m.depth_note ? `: ${m.depth_note}` : ''}` : '–'],
       ['Mean depth', m.mean_depth_cm != null ? `${fmt(m.mean_depth_cm)} cm` : '–'], ['Volume', m.volume_l != null ? `${fmt(m.volume_l, 2)} L` : '–'],
       ['Patch material', m.repair_material_kg != null ? `≈ ${fmt(m.repair_material_kg)} kg asphalt` : '–'], ['Depth method', m.depth_method || '–'],
       ['Circularity', fmt(m.circularity, 2)], ['Severity based on', m.severity_basis || '–']]
    : [['Length', `${fmt(m.length_cm)} cm`], ['Mean width', `${fmt(m.mean_width_cm * 10)} mm`], ['Max width (p95)', `${fmt(m.max_width_cm * 10)} mm`],
       ['Orientation', `${fmt(m.orientation_deg, 0)}° from driving direction`], ['Straightness', fmt(m.straightness, 2)],
       ['Branches / junctions', `${m.branches ?? '–'} / ${m.junctions ?? '–'}`], ['Enclosed cells', m.holes ?? '–'], ['Area', `${fmt(m.area_cm2, 0)} cm²`]]
  if (d.frames_seen) rows.push(['Seen in', `${d.frames_seen} frames, best at ${fmt(d.time_s)} s`])
  const profile = isPot ? (m.depth_profile || []).map(([x, y]) => ({ x, y })) : (m.width_profile_cm || []).map((w, i) => ({ x: i, y: +(w * 10).toFixed(1) }))
  return (
    <div className="detail">
      <div>
        {d.snapshot && <img src={api.file(id, d.snapshot)} alt={`${d.id} close-up`} />}
        {d.depth_snapshot && <img style={{ marginTop: 8 }} src={api.file(id, d.depth_snapshot)} alt={`${d.id} depth map`} />}
      </div>
      <div className="kv">{rows.map(([k, v]) => <Fragment key={k}><span>{k}</span><span>{v}</span></Fragment>)}<span>Action</span><span>{d.repair}</span></div>
      <div>
        {profile.length > 2 ? (
          <>
            <div className="chart-title">{isPot ? 'Cross-section through the deepest axis (cm)' : 'Width along the crack (mm)'}</div>
            <ResponsiveContainer width="100%" height={170}>
              {isPot ? (
                <AreaChart data={profile} margin={{ top: 6, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid stroke="#D6DBD8" vertical={false} />
                  <XAxis dataKey="x" type="number" unit=" cm" tick={{ fontSize: 12 }} domain={['dataMin', 'dataMax']} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <ReferenceLine y={0} stroke="#22292E" strokeDasharray="4 3" label={{ value: 'road surface', position: 'insideTopRight', fontSize: 11 }} />
                  <Tooltip formatter={(v) => [`${v} cm`, 'surface']} labelFormatter={(l) => `${l} cm along`} />
                  <Area type="monotone" dataKey="y" stroke="#3A444B" fill="#8A9590" fillOpacity={0.55} baseValue={0} />
                </AreaChart>
              ) : (
                <LineChart data={profile} margin={{ top: 6, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid stroke="#D6DBD8" vertical={false} />
                  <XAxis dataKey="x" hide />
                  <YAxis tick={{ fontSize: 12 }} />
                  <ReferenceLine y={6} stroke={SEV.moderate} strokeDasharray="4 3" label={{ value: '6 mm', fontSize: 11, position: 'insideTopLeft' }} />
                  <ReferenceLine y={19} stroke={SEV.high} strokeDasharray="4 3" label={{ value: '19 mm', fontSize: 11, position: 'insideTopLeft' }} />
                  <Tooltip formatter={(v) => [`${v} mm`, 'width']} labelFormatter={() => ''} />
                  <Line type="monotone" dataKey="y" stroke="#22292E" dot={false} strokeWidth={2} />
                </LineChart>
              )}
            </ResponsiveContainer>
          </>
        ) : <p className="note">No profile available.</p>}
      </div>
    </div>
  )
}

export default function Results({ report }) {
  const [open, setOpen] = useState(null)
  const id = report.analysis_id
  const s = report.summary || {}
  const defects = report.defects || []
  const assets = report.assets || []
  const media = report.media_type === 'video' ? report.annotated_video || report.annotated : report.annotated

  return (
    <section aria-label="Results">
      <div className="page-head" style={{ marginBottom: 14 }}>
        <div>
          <h2>{report.source_name || 'Result'}</h2>
          <p>{s.n_defects ? `${s.n_cracks} cracks and ${s.n_potholes} potholes found` : 'No cracks or potholes found on the road surface'}
            {s.n_joints ? `, ${s.n_joints} joints ignored` : ''}{s.n_assets ? `, ${s.n_assets} road assets checked (${s.assets_needing_action} need attention)` : ''}. Processed in {fmt(report.processing_s)} s.</p>
        </div>
        <div className="row">
          <a className="btn ghost small" href={api.sheet(id)} target="_blank" rel="noreferrer">Open inspection sheet</a>
          <a className="btn ghost small" href={api.csv(id)} download>Download CSV</a>
        </div>
      </div>

      <SceneStrip sc={report.scene} />
      <div className="results">
        <div>
          <div className="media">
            {report.media_type === 'video'
              ? (media ? <video src={api.file(id, media)} controls playsInline /> : <p className="empty">Annotated video was not written.</p>)
              : <img src={api.file(id, media)} alt="Road with detected defects outlined" />}
            <div className="media-bar">
              <span>Colour = severity. Pothole fill shows depth (blue shallow, red deep). White line = measured crack centreline.</span>
              {media && <a className="btn small" href={api.file(id, media)} download>Save {report.media_type}</a>}
            </div>
          </div>
          {report.confirmation && (
            <p className="note">{report.confirmation.confirmed} defects confirmed after appearing in at least {report.confirmation.min_hits} processed frames
              ({report.confirmation.confirm_seconds} s); {report.confirmation.discarded_candidates} short-lived detections were discarded.</p>
          )}
        </div>

        <div>
          <div className="plate">
            <div className="lbl">Road health index</div>
            <div className="score">{fmt(s.health_score, 0)}<small>/100</small></div>
            <div className="rating">{s.rating}</div>
            <div className="deduct"><span>Cracks −{fmt(s.deduct_cracks, 0)}</span><span>Potholes −{fmt(s.deduct_potholes, 0)}</span><span>{fmt(s.surveyed_area_m2)} m² surveyed</span></div>
          </div>
          <dl className="facts">
            <div><dt>Crack length</dt><dd>{fmt(s.total_crack_length_m, 2)}<small>m</small></dd></div>
            <div><dt>Widest crack</dt><dd>{fmt(s.max_crack_width_mm)}<small>mm</small></dd></div>
            <div><dt>Pothole area</dt><dd>{fmt(s.total_pothole_area_m2, 3)}<small>m²</small></dd></div>
            <div><dt>Deepest pothole</dt><dd>{fmt(s.max_pothole_depth_cm)}<small>cm</small></dd></div>
            <div><dt>Pothole volume</dt><dd>{fmt(s.total_pothole_volume_l, 1)}<small>L</small></dd></div>
            <div><dt>Patch material</dt><dd>{fmt(s.repair_material_kg, 0)}<small>kg</small></dd></div>
          </dl>
          <SeverityBar counts={s.severity_counts} />
          <p className="note">Camera: {report.camera?.mode}{report.camera?.cm_per_px_at_lower_centre ? `, ${report.camera.cm_per_px_at_lower_centre} cm/px near the bottom of the frame` : ''}. Health index is a PCI-style estimate, not a certified PCI survey.</p>
        </div>
      </div>

      {report.modes?.includes('assets') && (
        <>
          <h2 style={{ margin: '26px 0 8px' }}>Road assets</h2>
          {assets.length === 0
            ? <div className="empty panel"><strong>No road assets in view</strong>Signs, lights, guardrails, crossings, manholes and speed bumps are listed here when visible.</div>
            : <AssetTable assets={assets} id={id} />}
        </>
      )}
      <h2 style={{ margin: '26px 0 8px' }}>Road surface defects</h2>
      {defects.length === 0 ? (
        <div className="empty panel"><strong>Nothing to repair here</strong>Try a closer photo, or switch the capture preset if the road is far away.</div>
      ) : (
        <div className="table-wrap panel" style={{ padding: 0 }}>
          <table>
            <thead><tr>
              <th>ID</th><th>Type</th><th>Severity</th><th className="num">Length cm</th><th className="num">Width</th>
              <th className="num">Area m²</th><th className="num">Depth cm</th><th className="num">Confidence</th><th>Priority</th>
            </tr></thead>
            <tbody>
              {defects.map((d) => {
                const m = d.measurements || {}
                const isOpen = open === d.id
                return (
                  <Fragment key={d.id}>
                    <tr className={`clickable ${isOpen ? 'open' : ''}`} onClick={() => setOpen(isOpen ? null : d.id)} tabIndex={0}
                      onKeyDown={(e) => e.key === 'Enter' && setOpen(isOpen ? null : d.id)} aria-expanded={isOpen}>
                      <td className="idcell">{d.id}</td>
                      <td>{TYPE_LABEL[d.type]}{d.type === 'crack' ? `, ${d.subtype}` : ''}</td>
                      <td><span className={`tag ${d.severity === 'n/a' ? 'na' : d.severity}`}>{d.severity === 'n/a' ? 'joint' : d.severity}</span></td>
                      <td className="num">{fmt(m.length_cm, 0)}</td>
                      <td className="num">{d.type === 'pothole' ? `${fmt(m.width_cm, 0)} cm` : `${fmt(m.mean_width_cm * 10)} mm`}</td>
                      <td className="num">{d.type === 'pothole' ? fmt(m.area_m2, 3) : fmt(m.area_cm2 / 1e4, 4)}</td>
                      <td className="num">{d.type === 'pothole' ? <>{fmt(m.max_depth_cm)}{m.depth_confidence === 'low' ? <span title="low-confidence depth: verify on site"> *</span> : ''}</> : '–'}</td>
                      <td className="num">{fmt(d.confidence * 100, 0)}%</td>
                      <td>{d.priority}</td>
                    </tr>
                    {isOpen && <tr><td colSpan={9}><Detail d={d} id={id} /></td></tr>}
                  </Fragment>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
