from __future__ import annotations

import html
import time

def _f(v, d=1):
    return "–" if v is None or v == "" else f"{v:.{d}f}"

def inspection_sheet(a: dict, files_base: str) -> str:
    rep = a.get("report") or {}
    s = rep.get("summary", {})
    defects = rep.get("defects", [])
    media = rep.get("annotated") or rep.get("annotated_video")
    img = f'<img src="{files_base}{media}" alt="annotated">' if media and rep.get("media_type") == "image" else ""
    rows = []
    for d in defects:
        m = d.get("measurements", {})
        if d["type"] == "pothole":
            size = f"{_f(m.get('area_m2'), 3)} m², Ø {_f(m.get('equivalent_diameter_cm'), 0)} cm"
            extra = f"depth {_f(m.get('max_depth_cm'))} cm, {_f(m.get('volume_l'), 1)} L"
        else:
            size = f"L {_f(m.get('length_cm'), 0)} cm"
            extra = f"width {_f((m.get('mean_width_cm') or 0) * 10)} mm (max {_f((m.get('max_width_cm') or 0) * 10)})"
        t = d["type"] + (f" – {d.get('subtype')}" if d["type"] == "crack" else "")
        rows.append(f"<tr><td><b>{d['id']}</b></td><td>{html.escape(t)}</td><td class='sev {d['severity'].replace('/', '')}'>{d['severity']}</td>"
                    f"<td>{size}</td><td>{extra}</td><td>{html.escape(d.get('priority', ''))}</td><td>{html.escape(d.get('repair', ''))}</td></tr>")
    arows = []
    for x in rep.get("assets", []):
        m = x.get("measurements", {})
        arows.append(f"<tr><td><b>{x['id']}</b></td><td>{html.escape(x.get('label', ''))}</td>"
                     f"<td class='cond {x.get('condition', '')}'>{x.get('condition', '')} ({m.get('condition_score', '–')}/100)</td>"
                     f"<td>{html.escape('; '.join(x.get('damage', [])) or 'none')}</td>"
                     f"<td>{_f(m.get('distance_m')) + ' m' if m.get('distance_m') is not None else '–'}</td>"
                     f"<td>{html.escape(x.get('repair', ''))}</td></tr>")
    sc = rep.get("scene") or {}
    scene_line = ""
    if sc:
        fog = sc.get("fog_level", "none")
        scene_line = (f"Conditions: {sc.get('weather', '')}, {sc.get('lighting', '')}, fog {fog}"
                      + (f" (visibility about {sc['visibility_m']} m)" if sc.get("visibility_m") else "")
                      + (", image dehazed before analysis" if sc.get("dehazed") else "") + ".")
    when = time.strftime("%d %b %Y, %H:%M", time.localtime(a.get("created_at", time.time())))
    loc = html.escape(a.get("road_name") or "")
    if a.get("lat") is not None:
        loc += f" ({a['lat']:.5f}, {a['lon']:.5f})"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Inspection {a['id']}</title>
<style>
body{{font:13px/1.45 'Barlow',Arial,sans-serif;color:#22292E;margin:28px;max-width:960px}}
h1{{font:600 24px 'Barlow Semi Condensed','Arial Narrow',sans-serif;margin:0}}
.meta{{color:#5F6A70;margin:4px 0 14px}}
.top{{display:grid;grid-template-columns:1.5fr 1fr;gap:18px;align-items:start}}
img{{width:100%;border-radius:4px}}
.plate{{background:#22292E;color:#fff;border:3px solid #F2B705;border-radius:8px;padding:10px 14px}}
.plate b{{font:700 54px/1 'Barlow Semi Condensed','Arial Narrow',sans-serif}}
dl{{display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;margin:12px 0 0}} dt{{color:#5F6A70}} dd{{margin:0;font-weight:600}}
table{{width:100%;border-collapse:collapse;margin-top:16px}} th{{text-align:left;border-bottom:2px solid #22292E;padding:5px}}
td{{border-bottom:1px solid #C9CFCC;padding:5px;vertical-align:top}}
.sev{{font-weight:600}} .high{{color:#D2372C}} .moderate{{color:#E3702B}} .low{{color:#B07514}}
.cond.good{{color:#2F8F5B;font-weight:600}} .cond.fair{{color:#B07514;font-weight:600}} .cond.poor{{color:#D2372C;font-weight:600}}
h2{{font:600 17px 'Barlow Semi Condensed','Arial Narrow',sans-serif;margin:18px 0 0}}
.foot{{color:#5F6A70;margin-top:14px;font-size:12px}}
@media print{{body{{margin:10mm}} .noprint{{display:none}}}}
</style></head><body>
<p class="noprint"><button onclick="print()">Print / save as PDF</button></p>
<h1>Road inspection sheet</h1>
<div class="meta">{html.escape(a.get('source_name') or '')}, {when}{', ' + loc if loc else ''}. Analysis {a['id']}<br>{html.escape(scene_line)}</div>
<div class="top"><div>{img}</div><div>
<div class="plate">Road health index<br><b>{_f(s.get('health_score'), 0)}</b>/100 &nbsp; {s.get('rating', '')}</div>
<dl><dt>Cracks</dt><dd>{s.get('n_cracks', 0)} ({_f(s.get('total_crack_length_m'), 2)} m)</dd>
<dt>Widest crack</dt><dd>{_f(s.get('max_crack_width_mm'))} mm</dd>
<dt>Potholes</dt><dd>{s.get('n_potholes', 0)} ({_f(s.get('total_pothole_area_m2'), 3)} m²)</dd>
<dt>Deepest pothole</dt><dd>{_f(s.get('max_pothole_depth_cm'))} cm</dd>
<dt>Pothole volume</dt><dd>{_f(s.get('total_pothole_volume_l'), 1)} L</dd>
<dt>Patch material</dt><dd>≈ {_f(s.get('repair_material_kg'), 0)} kg</dd>
<dt>Urgent (P1)</dt><dd>{s.get('urgent', 0)}</dd><dt>Surveyed</dt><dd>{_f(s.get('surveyed_area_m2'))} m²</dd></dl>
</div></div>
<h2>Road surface defects</h2>
<table><thead><tr><th>ID</th><th>Type</th><th>Severity</th><th>Size</th><th>Measurement</th><th>Priority</th><th>Action</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan=7>No defects found.</td></tr>'}</tbody></table>
{('<h2>Road assets</h2><table><thead><tr><th>ID</th><th>Asset</th><th>Condition</th><th>Findings</th><th>Distance</th><th>Action</th></tr></thead><tbody>' + ''.join(arows) + '</tbody></table>') if arows else ''}
<p class="foot">Severity: potholes per ASTM D6433 (max depth × diameter); cracks per FHWA LTPP mean width (≤6 mm low, 6–19 mm moderate, &gt;19 mm high).
Depths are monocular estimates; verify P1 items on site. Health index is PCI-style, not a certified PCI survey.</p>
</body></html>"""
