"""Self-contained HTML scouting report."""
from __future__ import annotations

import html
import math

from .metrics import LABELS
from .scoring import PlayerReport

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;
 --text-secondary:#666;--grid:#e4e4e0;--series-1:#257de0;--whisker:#191919;--mid:#b9b9b4}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;
 --series-1:#338ced;--whisker:#efefef;--mid:#555}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--whisker:#efefef;--mid:#555}
body{margin:0;background:var(--surface-1)}
.viz-root{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--text-primary);
 background:var(--surface-1);max-width:980px;margin:0 auto;padding:32px 24px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 8px}
.sub{color:var(--text-secondary);margin:0 0 20px}
.card{background:var(--surface-2);border-radius:10px;padding:18px 20px;margin:14px 0}
.hdr{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap}
.hero{font-size:40px;font-weight:650;font-variant-numeric:tabular-nums}
.muted{color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:500}
td.n{text-align:right}
td:first-child,td:nth-child(2){white-space:nowrap}
svg text{fill:var(--text-primary);font-size:12px}
svg .sec{fill:var(--text-secondary)}
.bar{fill:var(--series-1)}
.hit:hover + .bar, .bar:hover{opacity:.8}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
 border:1px solid var(--grid);border-radius:6px;padding:6px 9px;font-size:12px;display:none;
 box-shadow:0 2px 8px rgba(0,0,0,.15);max-width:280px}
ul.ev{margin:4px 0 0;padding-left:18px}ul.ev li{margin:2px 0}
.note{font-size:12px;color:var(--text-secondary)}
details summary{cursor:pointer;color:var(--text-secondary)}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.innerHTML=el.dataset.tip;tip.style.display='block';
  tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px'});
 el.addEventListener('mouseleave',()=>tip.style.display='none');});
"""


def _bars(r: PlayerReport) -> str:
    W, row, left, right = 900, 34, 190, 70
    plot = W - left - right
    H = row * len(LABELS) + 34
    x = lambda v: left + plot * max(0, min(100, v)) / 100
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Metric grades for {html.escape(r.player_id)}">']
    for t in (0, 25, 50, 75, 100):
        out.append(f'<line x1="{x(t)}" x2="{x(t)}" y1="4" y2="{H-26}" stroke="var(--grid)" stroke-width="1"/>')
        out.append(f'<text class="sec" x="{x(t)}" y="{H-8}" text-anchor="middle">{t}</text>')
    out.append(f'<line x1="{x(50)}" x2="{x(50)}" y1="4" y2="{H-26}" stroke="var(--mid)" stroke-dasharray="3 3"/>')
    for i, (m, label) in enumerate(LABELS.items()):
        g = r.grades[m]
        y = 8 + i * row
        bh = 14
        w = max(0.0, x(g.score) - left)
        raw = "—" if math.isnan(g.raw) else f"{g.raw:.0f}"
        pct = "" if g.percentile is None else f"<br>Position percentile: {g.percentile:.0f}"
        tipt = html.escape(f"<b>{label}</b><br>Grade {g.score:.0f} ± {1.96*g.stderr:.0f} (95%)"
                           f"<br>Unshrunk mean {raw} over {g.n} reps<br>Reliability: {g.reliability}", quote=True) + pct
        out.append(f'<text x="{left-10}" y="{y+bh-2}" text-anchor="end">{label}</text>')
        out.append(f'<rect class="hit" x="{left}" y="{y-6}" width="{plot}" height="{row}" fill="transparent" data-tip="{tipt}"/>')
        out.append(f'<path class="bar" data-tip="{tipt}" d="M{left},{y} h{max(0, w-4)} a4,4 0 0 1 4,4 v{bh-8} a4,4 0 0 1 -4,4 h-{max(0, w-4)} z"/>')
        if g.n and not math.isnan(g.stderr):
            lo, hi = x(g.score - 1.96 * g.stderr), x(g.score + 1.96 * g.stderr)
            cy = y + bh / 2
            out.append(f'<line x1="{lo}" x2="{hi}" y1="{cy}" y2="{cy}" stroke="var(--whisker)" stroke-width="1.5" opacity=".55"/>')
        out.append(f'<text x="{W-right+8}" y="{y+bh-2}">{g.score:.0f}'
                   f'<tspan class="sec"> · n={g.n}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


_PLAY_LABELS: dict[str, str] = {}


def _desc(play_id: str) -> str:
    d = _PLAY_LABELS.get(play_id)
    return f' <span class="muted">{html.escape(d[:90])}</span>' if d else ""


def _player(r: PlayerReport) -> str:
    pct = "" if r.composite_percentile is None else f'<span class="muted">{r.composite_percentile:.0f}th pct among {html.escape(r.group)}s</span>'
    rows = []
    for m, label in LABELS.items():
        g = r.grades[m]
        raw = "—" if math.isnan(g.raw) else f"{g.raw:.1f}"
        p = "—" if g.percentile is None else f"{g.percentile:.0f}"
        rows.append(f"<tr><td>{label}</td><td class=n>{g.score:.1f}</td><td class=n>{raw}</td>"
                    f"<td class=n>±{1.96*g.stderr if g.n else float('nan'):.1f}</td><td class=n>{g.n}</td>"
                    f"<td>{g.reliability}</td><td class=n>{p}</td></tr>")
    flags = []
    weakest = sorted((g for g in r.grades.values() if g.n >= 3 and g.score < 50), key=lambda g: g.score)[:2]
    for g in weakest:
        reps = [o for o in r.worst_reps(g.metric, 3) if o.score < 0.35]
        if not reps:
            continue
        items = "".join(f"<li><b>{html.escape(o.play_id)}</b>{_desc(o.play_id)} — {html.escape(o.detail)} "
                        f"<span class=muted>(rep score {100*o.score:.0f})</span></li>" for o in reps)
        flags.append(f"<div><b>{g.label}</b> — film to pull:<ul class=ev>{items}</ul></div>")
    return f"""
<div class="card">
 <div class="hdr"><h2 style="margin:0">{html.escape(r.name or r.player_id)}</h2>
  <span class="muted">{html.escape(" · ".join(x for x in (r.team, r.position) if x))} · {r.plays} plays{"" if not r.name else " · id " + html.escape(r.player_id)}</span></div>
 <div class="hdr"><span class="hero">{r.composite:.0f}</span><span class="muted">Processing composite (0–100, 50 = neutral prior)</span>{pct}</div>
 {_bars(r)}
 <p class="note">Bar = grade shrunk toward 50 in proportion to how few reps back it; whisker = 95% interval.</p>
 {''.join(flags)}
 <details><summary>Table view</summary>
 <table><tr><th>Metric</th><th>Grade</th><th>Raw</th><th>95% ±</th><th>Reps</th><th>Reliability</th><th>Pctile</th></tr>
 {''.join(rows)}</table></details>
</div>"""


def render_html(reports: list[PlayerReport], title: str = "Football IQ — processing report",
                subtitle: str = "", notes: list[str] | None = None,
                play_labels: dict[str, str] | None = None) -> str:
    _PLAY_LABELS.clear()
    _PLAY_LABELS.update(play_labels or {})
    ranked = sorted(reports, key=lambda r: (r.team, r.group, -r.composite))
    summary = "".join(
        f"<tr><td>{html.escape(r.name or r.player_id)}</td><td>{html.escape(r.team)} {html.escape(r.position)}</td><td class=n>{r.plays}</td>"
        f"<td class=n><b>{r.composite:.0f}</b></td>"
        + "".join(f"<td class=n>{r.grades[m].score:.0f}</td>" for m in LABELS) + "</tr>"
        for r in ranked)
    heads = "".join(f"<th>{LABELS[m].split()[0]}</th>" for m in LABELS)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body><div class="viz-root">
<h1>{html.escape(title)}</h1><p class="sub">{html.escape(subtitle)}</p>
{"".join(f'<p class="note">{html.escape(n)}</p>' for n in (notes or []))}
<div class="card"><table><tr><th>Player</th><th>Pos</th><th>Plays</th><th>Composite</th>{heads}</tr>{summary}</table></div>
{''.join(_player(r) for r in ranked)}
<p class="note">Grades describe processing as visible in tracking: where a player goes, how fast, and whether it matched the call.
Communication is low-confidence unless calls/signals were tagged. Synthetic or small-sample data should not drive personnel decisions.</p>
<div id="tip"></div></div><script>{JS}</script></body></html>"""
