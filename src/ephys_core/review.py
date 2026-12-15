"""Hand-verification pages: step through candidate events and label each one by keyboard.

A detector's candidates are only as good as someone's look at them. ``write_review`` writes a
self-contained folder (``index.html`` + ``data.js``, no server, opens from disk) that shows, for
every event, any number of *panels* of traces cut around it, the event's fields, and a list of all
events with their labels. Labels are kept in the browser (``localStorage``) and exported / imported
as CSV, so a labelled set is a small file next to the candidates.

    from ephys_core.review import Panel, snippets, write_review

    t_ms, lam = snippets(t, X, times, pre_s=0.15, post_s=0.15)         # (n_events, n_channels, n)
    panels = [Panel("laminar LFP", t_ms, lam, names, kind="stack"),
              Panel("ripple band", t_ms, rip[:, None], ["A_CH8"])]
    write_review(out_dir, events, panels, title="U1 20261208 SWR candidates")

Each event is a dict with ``t`` (s, the panels' 0); ``start`` / ``end`` (s) shade its extent, and
every other scalar field is shown in the info box and can be listed as a column. Keys in the page:
← / → (j / k) previous / next, 1 = yes, 2 = no, 3 = unsure, 0 = clear (each label advances),
+ / − trace gain, u = jump to the next unlabelled event.

Panel kinds: ``stack`` draws the traces one above the other with one gain (a laminar profile),
``lines`` overlays them on one autoscaled axis, ``rows`` gives each trace its own autoscaled row.
Data travel as int16 with one scale per (event, trace), so a large artefact on one event does not
flatten every other one.
"""
from __future__ import annotations

import base64
import csv
import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = ["Panel", "snippets", "write_review", "write_browse", "read_labels", "read_ratings", "agreement", "cohen_kappa",
           "fleiss_kappa", "LABELS", "serve", "refresh_pages"]

LABELS = {"1": "yes", "2": "no", "3": "unsure"}


@dataclass
class Panel:
    title: str
    t_ms: np.ndarray                     # (n,) time of each sample relative to the event, ms
    data: np.ndarray                     # (n_events, n_traces, n)
    labels: Sequence[str]
    kind: str = "rows"                   # "stack" | "lines" | "rows"
    colors: Sequence[str] | None = None
    units: str = ""
    height: int = 160                    # px
    hlines: dict[str, float] = field(default_factory=dict)   # label -> y value drawn dashed (thresholds)
    highlight: Sequence[str] = ()        # stack: trace labels drawn bold

    def __post_init__(self) -> None:
        self.t_ms = np.asarray(self.t_ms, dtype=float)
        self.data = np.asarray(self.data, dtype=float)
        if self.data.ndim == 2:
            self.data = self.data[:, None, :]
        if self.data.shape[1] != len(self.labels) or self.data.shape[2] != self.t_ms.size:
            raise ValueError(f"panel {self.title!r}: data {self.data.shape} does not match "
                             f"{len(self.labels)} labels x {self.t_ms.size} samples")
        if self.kind not in ("stack", "lines", "rows"):
            raise ValueError(f"panel kind must be stack, lines or rows, not {self.kind!r}")


def snippets(t: np.ndarray, X: np.ndarray, times: Iterable[float], pre_s: float, post_s: float,
             fs: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(t_ms, S): windows of ``X`` (n_channels x n, or n) around each time on the grid of ``t``.

    S is (n_events, n_channels, n_samples); samples outside the recording are NaN (drawn as gaps).
    The grid is the nominal rate ``fs`` (default: from the median step of ``t``), so every window has
    the same length even where ``t`` has small irregularities; each window starts at the sample
    nearest to ``time - pre_s``."""
    t = np.asarray(t, dtype=float)
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[None, :]
    fs = float(fs) if fs else 1.0 / float(np.median(np.diff(t)))
    n_pre, n_post = int(round(pre_s * fs)), int(round(post_s * fs))
    n = n_pre + n_post + 1
    times = np.asarray(list(times), dtype=float)
    S = np.full((times.size, X.shape[0], n), np.nan, dtype=np.float32)
    centre = np.searchsorted(t, times)
    centre = np.clip(centre, 0, t.size - 1)
    prev = np.clip(centre - 1, 0, t.size - 1)
    centre = np.where(np.abs(t[prev] - times) < np.abs(t[centre] - times), prev, centre)
    for k, c in enumerate(centre):
        a, b = c - n_pre, c + n_post + 1
        lo, hi = max(a, 0), min(b, t.size)
        if hi > lo:
            S[k, :, lo - a:hi - a] = X[:, lo:hi]
    return (np.arange(n) - n_pre) / fs * 1000.0, S


def _encode(data: np.ndarray) -> tuple[str, list]:
    """int16 base64 + one float scale per (event, trace); NaN -> -32768."""
    d = np.asarray(data, dtype=float)
    finite = np.isfinite(d)
    scale = np.nanmax(np.where(finite, np.abs(d), 0.0), axis=2)
    scale = np.where(scale > 0, scale, 1.0)
    q = np.where(finite, np.round(d / scale[..., None] * 32767.0), -32768).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii"), np.round(scale / 32767.0, 9).tolist()


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def write_review(out_dir: str | Path, events: list[dict], panels: list[Panel], title: str,
                 columns: Sequence[str] | None = None, notes: str = "", key: str | None = None,
                 labels: dict[str, str] | None = None, rater: bool = False, fields: Sequence[str] | None = None,
                 shade: bool = True, outline: tuple[str, str] | None = None,
                 markers: Sequence[tuple[str, str, str]] = (), legend: Sequence[tuple[str, str]] = (),
                 outline_latency: Sequence[str] = ()) -> Path:
    """Write ``out_dir/index.html`` + ``out_dir/data.js``. ``columns``: event fields listed in the
    event table (default: ``id``, ``t`` and up to 4 more). ``key`` names the localStorage slot the
    labels live in (default: the title), so two pages never share labels by accident. ``labels``
    maps the label keys 1-9 to names (default 1 yes, 2 no, 3 unsure). Returns the page path.

    For several raters: ``rater=True`` asks each person's name on first open, keeps labels per name,
    and exports them with a ``rater`` column; ``fields`` keeps only those event fields in the page
    (``id`` and ``t`` always), so a blind page carries no detector scores or source at all, not even
    in ``data.js``; ``shade=False`` drops the start/end shading, which would show which detector
    found the event. ``outline=("start2", "end2")`` draws a second extent (another definition of
    the event's start and end, from those two event fields) as a dashed box. ``markers`` are
    ``(field, colour, name)``: a vertical line on every panel at that event field's time (s), where
    the event has it. ``legend`` is ``(colour, text)`` pairs shown above the panels.
    ``outline_latency`` names marker fields whose latency from the outline's start and to its end
    is written on the dashed box (first panel) and listed with the event's fields. Compare the exported files with :func:`read_ratings` and :func:`agreement`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(events)
    for p in panels:
        if p.data.shape[0] != n:
            raise ValueError(f"panel {p.title!r} has {p.data.shape[0]} events, expected {n}")
    evs = []
    for i, e in enumerate(events):
        if "t" not in e:
            raise ValueError("every event needs a time 't' (s)")
        d = {k: _jsonable(v) for k, v in e.items()}
        d.setdefault("id", i)
        if fields is not None:
            d = {k: v for k, v in d.items() if k in ("id", "t", *fields)}
        evs.append(d)
    if columns is None:
        extra = [k for k in evs[0] if k not in ("id", "t", "start", "end")][:4] if evs else []
        columns = ["id", "t", *extra]
    pan = []
    for p in panels:
        b64, scale = _encode(p.data)
        pan.append({"title": p.title, "t_ms": np.round(p.t_ms, 4).tolist(), "labels": list(p.labels),
                    "kind": p.kind, "colors": list(p.colors) if p.colors else None, "units": p.units,
                    "height": int(p.height), "hlines": {k: float(v) for k, v in p.hlines.items()},
                    "highlight": list(p.highlight), "n_tr": int(p.data.shape[1]), "n_s": int(p.data.shape[2]),
                    "b64": b64, "scale": scale})
    payload = {"title": title, "key": key or title, "notes": notes, "columns": list(columns), "events": evs,
               "panels": pan, "labels": labels or LABELS, "rater": bool(rater), "shade": bool(shade),
               "outline": list(outline) if outline else None,
               "markers": [list(m) for m in markers], "legend": [list(x) for x in legend],
               "outline_latency": list(outline_latency)}
    (out / "data.js").write_text("window.REVIEW = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    page = _PAGE.replace("__TITLE__", html.escape(title))
    path = out / "index.html"
    path.write_text(page)
    return path


def write_browse(review_dir: str | Path, labels: dict[int, str], name: str = "browse.html", title: str | None = None,
                 rater: str = "") -> Path:
    """A view-only page next to an existing review page (shares its ``data.js``) that flips through
    events by their hand label: the filter starts on the first label class, the list shows only
    labelled events, and labelling keys are off. ``labels`` is {event id: label}, e.g. from
    :func:`read_labels`. Returns the page path."""
    d = Path(review_dir)
    page = (d / "index.html").read_text()
    js = {"labels": {str(k): v for k, v in labels.items()}, "title": title, "rater": rater}
    stem = Path(name).stem
    (d / f"{stem}_labels.js").write_text("window.FIXED = " + json.dumps(js) + ";\n")
    page = page.replace('<script src="data.js"></script>', f'<script src="data.js"></script><script src="{stem}_labels.js"></script>')
    out = d / name
    out.write_text(page)
    return out


def read_ratings(paths: Iterable[str | Path]) -> dict[str, dict[int, str]]:
    """{rater: {event id: label}} from exported CSVs. The rater is the file's ``rater`` column, else
    the file name; two files of one rater are merged (the later file wins)."""
    out: dict[str, dict[int, str]] = {}
    for path in paths:
        path = Path(path)
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if not row.get("label"):
                    continue
                who = (row.get("rater") or "").strip() or path.stem
                out.setdefault(who, {})[int(float(row["id"]))] = row["label"].strip()
    return out


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of two raters' labels on the same items."""
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(table: Sequence[Sequence[str]]) -> float:
    """Fleiss' kappa; ``table`` holds one row per item with every rater's label (same count per row)."""
    rows = [list(r) for r in table]
    if not rows or len(rows[0]) < 2:
        return float("nan")
    n = len(rows[0])
    cats = sorted({x for r in rows for x in r})
    counts = np.array([[r.count(c) for c in cats] for r in rows], dtype=float)
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    p_j = counts.sum(0) / counts.sum()
    pe = float((p_j ** 2).sum())
    return 1.0 if pe == 1 else (float(p_i.mean()) - pe) / (1 - pe)


def agreement(ratings: dict[str, dict[int, str]], reference: str | None = None,
              binary: dict[str, str] | None = None) -> dict:
    """Inter-rater agreement. ``ratings`` as from :func:`read_ratings`. ``binary`` maps labels onto
    fewer classes before comparing (e.g. ``{"unsure": "no"}``); unmapped labels stay as they are.

    Returns ``pairwise`` (Cohen's kappa, percent agreement and n for every pair, on the items both
    rated), ``fleiss`` (on the items every rater labelled), ``items`` (id -> {rater: label}) and, with
    a ``reference`` rater, ``disagreements``: the items where any other rater differs from them."""
    m = (lambda x: binary.get(x, x)) if binary else (lambda x: x)
    R = {r: {i: m(l) for i, l in d.items()} for r, d in ratings.items()}
    raters = sorted(R)
    pairwise = []
    for x in range(len(raters)):
        for y in range(x + 1, len(raters)):
            a, b = R[raters[x]], R[raters[y]]
            ids = sorted(set(a) & set(b))
            la, lb = [a[i] for i in ids], [b[i] for i in ids]
            pairwise.append({"a": raters[x], "b": raters[y], "n": len(ids),
                             "agree": (sum(p == q for p, q in zip(la, lb)) / len(ids)) if ids else float("nan"),
                             "kappa": cohen_kappa(la, lb)})
    items: dict[int, dict[str, str]] = {}
    for r in raters:
        for i, l in R[r].items():
            items.setdefault(i, {})[r] = l
    full = [i for i in sorted(items) if len(items[i]) == len(raters)]
    out = {"raters": raters, "n_items": len(items), "n_all_rated": len(full), "pairwise": pairwise,
           "fleiss": fleiss_kappa([[items[i][r] for r in raters] for i in full]) if len(raters) > 2 else
           (pairwise[0]["kappa"] if pairwise else float("nan")),
           "items": items}
    if reference is not None:
        out["disagreements"] = [{"id": i, "reference": items[i][reference],
                                 **{r: items[i].get(r) for r in raters if r != reference}}
                                for i in sorted(items) if reference in items[i]
                                and any(l != items[i][reference] for r, l in items[i].items() if r != reference)]
    return out


def refresh_pages(root: str | Path) -> list[Path]:
    """Rewrite ``index.html`` of every review page under ``root`` (folders with ``data.js`` written by
    :func:`write_review`) from the current page template, keeping its title; ``data.js`` and the labels
    in the browser are untouched (same key). Returns the rewritten pages."""
    import re
    done = []
    for js in sorted(Path(root).rglob("data.js")):
        page = js.parent / "index.html"
        if js.name.startswith("._") or not page.exists() or "window.REVIEW" not in js.read_text()[:40]:
            continue
        m = re.search(r"<title>(.*?)</title>", page.read_text())
        page.write_text(_PAGE.replace("__TITLE__", m.group(1) if m else ""))
        done.append(page)
    return done


def serve(root: str | Path, port: int = 8765, host: str = "127.0.0.1") -> None:
    """Serve ``root`` (e.g. an ``_analysis`` folder) so review pages save their labels to disk.

    Open a page as ``http://127.0.0.1:<port>/<path to the review folder>/``; every label is written at
    once to ``<review folder>/../labels/<key>[_<rater>]_labels.csv`` (and still kept in the browser).
    Only files named ``*_labels.csv`` inside a ``labels`` folder under ``root`` can be written; the
    previous version of a file is kept as ``.bak``. Local only (127.0.0.1)."""
    import os
    import urllib.parse
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    root = Path(root).resolve()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_PUT(self):
            rel = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).lstrip("/")
            dest = (root / rel).resolve()
            if root not in dest.parents or dest.parent.name != "labels" or not dest.name.endswith("_labels.csv"):
                self.send_error(403, "only <...>/labels/*_labels.csv under the served folder can be written")
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > 20_000_000:
                self.send_error(413)
                return
            data = self.rfile.read(n)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                os.replace(dest, dest.with_suffix(".csv.bak"))
            tmp = dest.with_suffix(".csv.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            self.send_response(204)
            self.end_headers()

        def log_message(self, fmt, *args):
            if self.command == "PUT":
                super().log_message(fmt, *args)

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"serving {root} at http://{host}:{port}/  (labels save to <review folder>/../labels/; Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def read_labels(path: str | Path) -> dict[int, str]:
    """{event id: label} from a CSV the page exported (columns ``id`` and ``label``)."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("label"):
                out[int(float(row["id"]))] = row["label"]
    return out


_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2de;--acc:#2f6fb0;--yes:#2e7d4f;--no:#b23b3b;--uns:#b7811f}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--fg:#ecebe7;--mut:#9a9993;--line:#353431;--acc:#7fb0e0;--yes:#62b886;--no:#e07a7a;--uns:#ddb15a}}
*{box-sizing:border-box}body{margin:0;font:13px/1.4 -apple-system,system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:16px;align-items:center;padding:8px 14px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600}header .sp{flex:1}
button,select,input{font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:6px;padding:3px 8px;cursor:pointer}
button:hover{border-color:var(--acc)}
main{display:grid;grid-template-columns:minmax(0,1fr) 330px;height:calc(100vh - 46px)}
#plots{overflow:auto;padding:8px 14px}#side{border-left:1px solid var(--line);display:flex;flex-direction:column;min-height:0}
.ptitle{font-size:12px;color:var(--mut);margin:6px 0 2px}canvas{display:block;width:100%}
#info{padding:8px 12px;border-bottom:1px solid var(--line);font-size:12px;max-height:40vh;overflow:auto}
#info table{border-collapse:collapse;width:100%}#info td{padding:1px 4px;border-bottom:1px solid var(--line)}#info td:first-child{color:var(--mut)}
#list{overflow:auto;flex:1;font-size:12px}#list table{border-collapse:collapse;width:100%}
#list th{position:sticky;top:0;background:var(--bg);text-align:left;cursor:pointer;border-bottom:1px solid var(--line);padding:3px 4px;font-weight:600}
#list td{padding:2px 4px;border-bottom:1px solid var(--line);white-space:nowrap}#list tr.cur td{background:color-mix(in srgb,var(--acc) 18%,transparent)}
#list tr{cursor:pointer}.lab-yes{color:var(--yes);font-weight:600}.lab-no{color:var(--no);font-weight:600}.lab-unsure{color:var(--uns);font-weight:600}
#big{font-size:22px;font-weight:600}#prog{color:var(--mut)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:11px}
#notes{color:var(--mut);font-size:12px;padding:0 14px 6px}
</style></head><body>
<header><h1 id="ttl"></h1><span id="big"></span><span id="lab"></span><span class="sp"></span>
<span id="who"></span><span id="prog"></span>
<select id="filt"></select>
<button id="prev">←</button><button id="next">→</button>
<span id="saved"></span><button id="savebtn" hidden>Save to folder…</button>
<button id="exp">Export CSV</button><label><button id="impb">Import</button><input id="imp" type="file" accept=".csv" hidden></label>
<span style="color:var(--mut)"><kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> label · <kbd>0</kbd> clear · <kbd>u</kbd> next unlabelled · <kbd>+</kbd><kbd>−</kbd> gain</span></header>
<main><div id="plots"><div id="notes"></div></div><div id="side"><div id="info"></div><div id="list"></div></div></main>
<script src="data.js"></script>
<script>
const R = window.REVIEW, EV = R.events;
let RATER = '';
if (R.rater) {
  RATER = localStorage.getItem('review:' + R.key + ':rater') || '';
  while (!RATER) RATER = (prompt('Your name or initials (your labels are saved under it):') || '').trim().replace(/[^A-Za-z0-9._ -]+/g, '');
  localStorage.setItem('review:' + R.key + ':rater', RATER);
}
const FIX = window.FIXED || null;
const LK = FIX ? null : 'review:' + R.key + (RATER ? ':' + RATER : '');
if (FIX && FIX.title) R.title = FIX.title;
document.title = R.title; document.getElementById('ttl').textContent = R.title;
document.getElementById('notes').textContent = R.notes || '';
if ((R.legend || []).length) { const lg = document.createElement('div'); lg.style.cssText = 'padding:0 14px 6px;font-size:12px;display:flex;gap:14px;flex-wrap:wrap';
  lg.innerHTML = R.legend.map(([c, t]) => `<span><span style="display:inline-block;width:14px;height:10px;margin-right:5px;vertical-align:-1px;${c.startsWith('box:') ? 'border:1.5px dashed ' + c.slice(4) : c.startsWith('fill:') ? 'background:' + c.slice(5) : 'border-left:2px solid ' + c}"></span>${t}</span>`).join('');
  document.getElementById('notes').after(lg); }
let labels = FIX ? FIX.labels : JSON.parse(localStorage.getItem(LK) || '{}'), cur = 0, gain = 1, sortKey = null, sortDir = 1;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// decode panels
for (const p of R.panels) {
  const bin = atob(p.b64), buf = new Int16Array(bin.length / 2);
  for (let i = 0; i < buf.length; i++) { const lo = bin.charCodeAt(2*i), hi = bin.charCodeAt(2*i+1); let v = lo | (hi << 8); if (v >= 32768) v -= 65536; buf[i] = v; }
  p.q = buf; delete p.b64;
}
function trace(p, e, j) {
  const n = p.n_s, off = (e * p.n_tr + j) * n, s = p.scale[e][j], out = new Float32Array(n);
  for (let i = 0; i < n; i++) { const v = p.q[off + i]; out[i] = v === -32768 ? NaN : v * s; }
  return out;
}
const PAL = ['#2f6fb0','#c0612b','#2e7d4f','#8a4fb0','#b23b3b','#6b6b66','#b7811f','#1f8a8a'];
const canv = R.panels.map(p => { const d = document.createElement('div'); d.innerHTML = `<div class="ptitle">${p.title}${p.units ? ' (' + p.units + ')' : ''}</div>`; const c = document.createElement('canvas'); d.appendChild(c); document.getElementById('plots').appendChild(d); return c; });
function draw() {
  const e = EV[cur], fg = css('--fg'), mut = css('--mut'), line = css('--line'), acc = css('--acc');
  R.panels.forEach((p, pi) => {
    const c = canv[pi], W = c.clientWidth, H = p.height, dpr = window.devicePixelRatio || 1;
    c.width = W * dpr; c.height = H * dpr; c.style.height = H + 'px';
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const L = 90,   // one left margin for every panel, so the time axes line up
      Rm = 8, T = 6, B = 16, t = p.t_ms, t0 = t[0], t1 = t[t.length-1];
    const X = v => L + (v - t0) / (t1 - t0) * (W - L - Rm);
    // event extent + zero line
    if (R.shade && e.start != null && e.end != null) { g.fillStyle = acc + '22'; const a = X((e.start - e.t) * 1000), b = X((e.end - e.t) * 1000); g.fillRect(Math.max(a, L), T, Math.min(b, W - Rm) - Math.max(a, L), H - T - B); }
    if (R.outline && e[R.outline[0]] != null && e[R.outline[1]] != null) { const a = X((e[R.outline[0]] - e.t) * 1000), b = X((e[R.outline[1]] - e.t) * 1000);
      g.save(); g.setLineDash([5, 3]); g.strokeStyle = '#d9822b'; g.lineWidth = 1.5; g.strokeRect(Math.max(a, L), T + 1, Math.min(b, W - Rm) - Math.max(a, L), H - T - B - 2); g.restore();
      if (pi === 0) { const s0 = e[R.outline[0]], s1 = e[R.outline[1]], fmt = v => (v >= 0 ? '+' : '') + v.toFixed(1);
        const lines = [`${((s1 - s0) * 1000).toFixed(1)} ms long`].concat((R.outline_latency || []).filter(f => e[f] != null).map(f => {
          const nm = ((R.markers || []).find(m => m[0] === f) || [f, '', f])[2]; return `${nm}: ${fmt((e[f] - s0) * 1000)} ms from start, ${fmt((e[f] - s1) * 1000)} ms from end`; }));
        g.save(); g.font = '11px system-ui'; g.textAlign = 'left'; const tx = Math.min(Math.max(b + 6, L + 4), W - Rm - 4); const right = tx + 260 > W - Rm;
        g.textAlign = right ? 'right' : 'left'; const xx = right ? Math.max(a, L) - 6 : tx;
        lines.forEach((ln, i) => { g.fillStyle = css('--bg'); const w = g.measureText(ln).width; g.globalAlpha = 0.8; g.fillRect(right ? xx - w - 2 : xx - 2, T + 4 + 14 * i, w + 4, 13); g.globalAlpha = 1; g.fillStyle = '#d9822b'; g.fillText(ln, xx, T + 14 + 14 * i); });
        g.restore(); } }
    for (const [f, col] of (R.markers || [])) { if (e[f] == null) continue; const xm = X((e[f] - e.t) * 1000); if (xm < L || xm > W - Rm) continue;
      g.save(); g.strokeStyle = col; g.lineWidth = 1.5; g.beginPath(); g.moveTo(xm, T); g.lineTo(xm, H - B); g.stroke(); g.restore(); }
    g.strokeStyle = line; g.beginPath(); g.moveTo(X(0), T); g.lineTo(X(0), H - B); g.stroke();
    g.fillStyle = mut; g.font = '10px system-ui'; g.textAlign = 'center';
    const span = t1 - t0, step = [1,2,5,10,20,50,100,200,500,1000,2000,5000].find(s => span / s <= 8) || 10000;
    for (let v = Math.ceil(t0 / step) * step; v <= t1; v += step) g.fillText(Math.abs(v) >= 1000 ? (v/1000)+' s' : v+' ms', X(v), H - 4);
    g.textAlign = 'right';
    const trs = [...Array(p.n_tr).keys()].map(j => trace(p, cur, j));
    const path = (y, Y, col, w) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath(); let up = false; for (let i = 0; i < y.length; i++) { if (isNaN(y[i])) { up = false; continue; } const xx = X(t[i]), yy = Y(y[i]); if (!up) { g.moveTo(xx, yy); up = true; } else g.lineTo(xx, yy); } g.stroke(); };
    if (p.kind === 'stack') {
      const dy = (H - T - B) / p.n_tr;
      // one gain for the whole stack: robust amplitude over all traces of this event
      const all = []; trs.forEach(y => { for (let i = 0; i < y.length; i += 3) if (!isNaN(y[i])) all.push(Math.abs(y[i] - y[0])); });
      all.sort((a, b) => a - b); const amp = (all[Math.floor(all.length * 0.98)] || 1);
      trs.forEach((y, j) => { const base = T + dy * (j + 0.5), m = y.find(v => !isNaN(v)) || 0, hi = p.highlight.includes(p.labels[j]);
        path(y, v => base - (v - m) / amp * dy * 1.6 * gain, hi ? acc : fg, hi ? 1.4 : 0.7);
        g.fillStyle = hi ? acc : mut; g.fillText(p.labels[j], L - 4, base + 3); });
    } else {
      const rows = p.kind === 'rows' ? p.n_tr : 1, rh = (H - T - B) / rows;
      for (let r = 0; r < rows; r++) {
        const js = p.kind === 'rows' ? [r] : [...Array(p.n_tr).keys()];
        let lo = Infinity, hi = -Infinity; js.forEach(j => trs[j].forEach(v => { if (!isNaN(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
        Object.entries(p.hlines).forEach(([k, v]) => { if (js.some(j => p.labels[j] === k) || p.kind === 'lines') { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
        if (!isFinite(lo)) { lo = 0; hi = 1; } if (hi === lo) hi = lo + 1; const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
        const y0 = T + r * rh, Y = v => y0 + rh - (v - lo) / (hi - lo) * rh;
        g.strokeStyle = line; g.lineWidth = 1; g.beginPath(); g.moveTo(L, y0 + rh); g.lineTo(W - Rm, y0 + rh); g.stroke();
        g.fillStyle = mut; g.fillText(hi.toPrecision(3), L - 4, y0 + 10); g.fillText(lo.toPrecision(3), L - 4, y0 + rh - 2);
        Object.entries(p.hlines).forEach(([k, v]) => { if (p.kind === 'lines' || js.some(j => p.labels[j] === k)) { g.setLineDash([4, 3]); g.strokeStyle = mut; g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W - Rm, Y(v)); g.stroke(); g.setLineDash([]); } });
        js.forEach((j, n) => { const col = (p.colors && p.colors[j]) || PAL[j % PAL.length]; path(trs[j], Y, col, 1);
          g.fillStyle = col; g.textAlign = 'left'; g.fillText(p.labels[j], L + 4 + (p.kind === 'lines' ? n * 110 : 0), y0 + 10); g.textAlign = 'right'; });
      }
    }
  });
  const lab = labels[e.id]; document.getElementById('big').textContent = `#${e.id}  t = ${(+e.t).toFixed(3)} s`;
  const le = document.getElementById('lab'); le.textContent = lab || 'unlabelled'; le.className = lab ? 'lab-' + lab : '';
  const n = Object.keys(labels).length; document.getElementById('prog').textContent = `${cur + 1}/${EV.length} · ${n} labelled`;
  const extra = {}; if (R.outline && e[R.outline[0]] != null && e[R.outline[1]] != null) (R.outline_latency || []).forEach(f => { if (e[f] != null) { extra[f + ' − ' + R.outline[0] + ' ms'] = (e[f] - e[R.outline[0]]) * 1000; extra[f + ' − ' + R.outline[1] + ' ms'] = (e[f] - e[R.outline[1]]) * 1000; } });
  document.getElementById('info').innerHTML = '<table>' + Object.entries({...e, ...extra}).filter(([k, v]) => v !== null && typeof v !== 'object').map(([k, v]) => `<tr><td>${k}</td><td>${typeof v === 'number' ? +v.toPrecision(5) : v}</td></tr>`).join('') + '</table>';
  list();
}
function visible() {
  const f = document.getElementById('filt').value;
  let idx = [...EV.keys()].filter(i => f === 'all' ? true : f === 'unlabelled' ? !labels[EV[i].id] : f.startsWith('lab:') ? labels[EV[i].id] === f.slice(4) : String(EV[i][f.split('=')[0]]) === f.split('=')[1]);
  if (sortKey) idx.sort((a, b) => { const x = sortKey === 'label' ? (labels[EV[a].id] || '') : EV[a][sortKey], y = sortKey === 'label' ? (labels[EV[b].id] || '') : EV[b][sortKey]; return (x > y ? 1 : x < y ? -1 : 0) * sortDir; });
  return idx;
}
function list() {
  const cols = [...R.columns, 'label'], idx = visible();
  const fmt = v => typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(2)) : (v ?? '');
  document.getElementById('list').innerHTML = '<table><tr>' + cols.map(c => `<th data-k="${c}">${c}${sortKey === c ? (sortDir > 0 ? ' ↑' : ' ↓') : ''}</th>`).join('') + '</tr>' +
    idx.map(i => { const e = EV[i], l = labels[e.id] || ''; return `<tr data-i="${i}" class="${i === cur ? 'cur' : ''}">` + cols.map(c => c === 'label' ? `<td class="lab-${l}">${l}</td>` : `<td>${fmt(e[c])}</td>`).join('') + '</tr>'; }).join('') + '</table>';
  const row = document.querySelector('#list tr.cur'); if (row) row.scrollIntoView({block: 'nearest'});
}
document.getElementById('list').addEventListener('click', ev => { const th = ev.target.closest('th'); if (th) { const k = th.dataset.k; sortDir = sortKey === k ? -sortDir : 1; sortKey = k; list(); return; } const tr = ev.target.closest('tr[data-i]'); if (tr) { cur = +tr.dataset.i; draw(); } });
// filter options: all, unlabelled, per label, and per value of any column with few distinct values
(function () { const s = document.getElementById('filt'), opts = [['all', 'all events'], ['unlabelled', 'unlabelled']];
  Object.values(R.labels).forEach(l => opts.push(['lab:' + l, 'labelled ' + l]));
  R.columns.forEach(c => { const vals = [...new Set(EV.map(e => e[c]))]; if (vals.length > 1 && vals.length <= 8) vals.forEach(v => opts.push([c + '=' + v, c + ' = ' + v])); });
  s.innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join(''); s.onchange = () => { const idx = visible(); if (idx.length && !idx.includes(cur)) cur = idx[0]; draw(); }; })();
function move(d) { const idx = visible(); if (!idx.length) return; let k = idx.indexOf(cur); k = k < 0 ? 0 : Math.min(Math.max(k + d, 0), idx.length - 1); cur = idx[k]; draw(); }
// ---- saving ---------------------------------------------------------------------------------------
// Labels always go to this browser's localStorage. They also go to a CSV in the analysis folder:
//  * served by `python -m ephys_core.review serve <root>` (http): every change is written to ../labels/<file>
//  * opened from disk in Chrome / Edge / Arc / Brave: "Save to folder…" picks the file once, then every change is written to it
//  * otherwise only Export CSV takes them out of the browser.
const SERVED = location.protocol === 'http:' || location.protocol === 'https:';
const SAVE_URL = '../labels/' + fileName();
let fileHandle = null, saveTimer = null, dirty = false, loaded = !SERVED;
function setStatus(ok, msg) { const s = document.getElementById('saved'); s.textContent = msg; s.style.color = ok ? 'var(--yes)' : 'var(--no)'; s.style.fontWeight = ok ? '' : '600'; }
function save() {
  if (FIX) return;
  localStorage.setItem(LK, JSON.stringify(labels));
  dirty = true; clearTimeout(saveTimer); saveTimer = setTimeout(flush, 300);
}
async function flush() {
  if (FIX || !loaded) return;
  const n = Object.keys(labels).length, txt = csvText(), when = new Date().toLocaleTimeString();
  try {
    if (SERVED) {
      const r = await fetch(SAVE_URL, {method: 'PUT', body: txt, headers: {'Content-Type': 'text/csv'}});
      if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
      dirty = false; setStatus(true, `✓ ${n} labels saved to labels/${fileName()} (${when})`);
    } else if (fileHandle && (await fileHandle.queryPermission({mode: 'readwrite'})) === 'granted') {
      const w = await fileHandle.createWritable(); await w.write(txt); await w.close();
      dirty = false; setStatus(true, `✓ ${n} labels saved to ${fileHandle.name} (${when})`);
    } else {
      setStatus(false, `${n} labels in this browser only: ` + (window.showSaveFilePicker ? 'click Save to folder…' : 'use Export CSV'));
    }
  } catch (err) { setStatus(false, `NOT saved to the folder (${err.message}); labels are still in this browser`); }
}
function parseLabels(txt) {   // {id: label} from an exported CSV (quoted fields allowed)
  const rows = [], re = /("([^"]|"")*"|[^,\r\n]*)(,|\r?\n|$)/g; let row = [], m;
  while ((m = re.exec(txt)) && m[0] !== '') { let v = m[1]; if (v.startsWith('"')) v = v.slice(1, -1).replace(/""/g, '"'); row.push(v); if (m[3] !== ',') { rows.push(row); row = []; } }
  const head = rows.shift() || [], ii = head.indexOf('id'), li = head.indexOf('label'), out = {};
  if (ii < 0 || li < 0) throw new Error('CSV needs id and label columns');
  rows.forEach(c => { const lab = (c[li] || '').trim(); if (c[ii] !== undefined && c[ii] !== '' && lab) out[c[ii]] = lab; });
  return out;
}
function merge(got) { let n = 0; for (const [id, l] of Object.entries(got)) if (!labels[id]) { labels[id] = l; n++; } return n; }
function idb(put, val) { return new Promise((res, rej) => { const o = indexedDB.open('ephys-review', 1);
  o.onupgradeneeded = () => o.result.createObjectStore('h');
  o.onsuccess = () => { const st = o.result.transaction('h', put ? 'readwrite' : 'readonly').objectStore('h'), q = put ? st.put(val, LK) : st.get(LK);
    q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); };
  o.onerror = () => rej(o.error); }); }
window.addEventListener('beforeunload', ev => { if (dirty && !FIX) { flush(); ev.preventDefault(); ev.returnValue = ''; } });
function setLab(l) { if (FIX) return; const id = EV[cur].id; if (l) labels[id] = l; else delete labels[id]; save(); move(1); if (!l) draw(); }
document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.metaKey || ev.ctrlKey) return;
  const k = ev.key;
  if (k === 'ArrowRight' || k === 'j') move(1); else if (k === 'ArrowLeft' || k === 'k') move(-1);
  else if (R.labels[k]) setLab(R.labels[k]); else if (k === '0' || k === 'Backspace') setLab(null);
  else if (k === '+' || k === '=') { gain *= 1.25; draw(); } else if (k === '-' || k === '_') { gain /= 1.25; draw(); }
  else if (k === 'u') { const idx = visible(), s = idx.indexOf(cur); const nx = [...idx.slice(s + 1), ...idx.slice(0, s + 1)].find(i => !labels[EV[i].id]); if (nx != null) { cur = nx; draw(); } }
  else return; ev.preventDefault();
});
document.getElementById('prev').onclick = () => move(-1); document.getElementById('next').onclick = () => move(1);
function csvText() {
  const cols = Object.keys(EV[0]).filter(k => EV.every(e => e[k] === null || typeof e[k] !== 'object'));
  const q = v => { v = v ?? ''; v = String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  const rows = [[...cols, 'rater', 'label'].join(',')].concat(EV.map(e => [...cols.map(c => q(e[c])), q(RATER), labels[e.id] || ''].join(',')));
  return rows.join('\n') + '\n';
}
function fileName() { return (R.key + (RATER ? '_' + RATER : '')).replace(/[^A-Za-z0-9._-]+/g, '_') + '_labels.csv'; }
// Export: a save dialog where the browser has one (Chrome, Edge), else a download; the CSV is also
// shown in a box to copy, so labels can always leave the page even when downloads are blocked
document.getElementById('exp').onclick = async () => {
  const txt = csvText(), n = Object.keys(labels).length;
  let how = '';
  try {
    if (window.showSaveFilePicker) {
      const h = await showSaveFilePicker({suggestedName: fileName(), types: [{description: 'CSV', accept: {'text/csv': ['.csv']}}]});
      const w = await h.createWritable(); await w.write(txt); await w.close(); how = `saved as ${h.name}`;
    } else {
      const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([txt], {type: 'text/csv'}));
      a.download = fileName(); document.body.appendChild(a); a.click(); a.remove(); how = `downloaded as ${fileName()} (see your browser's Downloads list)`;
    }
  } catch (err) { if (err && err.name === 'AbortError') return; how = 'the browser blocked the file: copy the text below instead'; }
  showCsv(txt, `${n} labels ${how}.`);
};
function showCsv(txt, msg) {
  let box = document.getElementById('csvbox');
  if (!box) { box = document.createElement('div'); box.id = 'csvbox';
    box.style.cssText = 'position:fixed;right:16px;bottom:16px;width:420px;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px;z-index:9;box-shadow:0 4px 18px #0003';
    box.innerHTML = '<div id="csvmsg" style="margin-bottom:6px"></div><textarea id="csvta" readonly style="width:100%;height:140px;font:11px ui-monospace,monospace;background:transparent;color:inherit"></textarea><div style="margin-top:6px;display:flex;gap:8px"><button id="csvcopy">Copy</button><button id="csvclose">Close</button></div>';
    document.body.appendChild(box);
    document.getElementById('csvclose').onclick = () => box.remove();
    document.getElementById('csvcopy').onclick = async () => { const ta = document.getElementById('csvta'); ta.select(); try { await navigator.clipboard.writeText(ta.value); } catch (e) { document.execCommand('copy'); } document.getElementById('csvmsg').textContent = 'Copied: paste it into a .csv file or an email.'; };
  }
  document.getElementById('csvmsg').textContent = msg; document.getElementById('csvta').value = txt;
}
document.getElementById('impb').onclick = () => document.getElementById('imp').click();
document.getElementById('imp').onchange = async ev => {
  let got; try { got = parseLabels(await ev.target.files[0].text()); } catch (e) { alert(e.message); return; }
  Object.assign(labels, got); save(); draw(); alert(Object.keys(got).length + ' labels imported');
};
if (R.rater) { const w = document.getElementById('who'); w.innerHTML = `rater <b>${RATER}</b> <button id="chg">change</button>`;
  document.getElementById('chg').onclick = () => { localStorage.removeItem('review:' + R.key + ':rater'); location.reload(); }; }
if (FIX) {   // view-only: browse the labelled events class by class
  ['exp', 'impb'].forEach(id => document.getElementById(id).style.display = 'none');
  const s = document.getElementById('filt'); s.querySelectorAll('option').forEach(o => { if (!o.value.startsWith('lab:')) o.remove(); });
  [...s.options].forEach(o => { const l = o.value.slice(4); o.textContent = `${l} (${Object.values(labels).filter(v => v === l).length})`; });
  const hint = [...document.querySelectorAll('header span')].find(x => x.textContent.includes('label ·')); if (hint) hint.innerHTML = '<kbd>←</kbd><kbd>→</kbd> flip · pick a class in the menu · <kbd>+</kbd><kbd>−</kbd> gain' + (FIX.rater ? ` · labels by <b>${FIX.rater}</b>` : '');
  s.value = s.options[0].value; const idx = visible(); if (idx.length) cur = idx[0];
}
if (!FIX) {
  const sb = document.getElementById('savebtn');
  if (SERVED) {   // load what the folder already has (e.g. an earlier export), then keep it up to date
    fetch(SAVE_URL, {cache: 'no-store'}).then(r => r.ok ? r.text() : '').then(txt => { if (txt) merge(parseLabels(txt)); })
      .catch(err => setStatus(false, 'could not read labels/' + fileName() + ': ' + err.message))
      .finally(() => { loaded = true; localStorage.setItem(LK, JSON.stringify(labels)); draw(); dirty = true; flush(); });
  } else if (window.showSaveFilePicker) {
    sb.hidden = false;
    idb(false).then(h => { if (h) { fileHandle = h; sb.textContent = 'Resume saving to ' + h.name; } }).catch(() => {}).finally(flush);
    sb.onclick = async () => {
      try {
        if (fileHandle && (await fileHandle.queryPermission({mode: 'readwrite'})) !== 'granted') await fileHandle.requestPermission({mode: 'readwrite'});
        else {
          fileHandle = await showSaveFilePicker({suggestedName: fileName(), types: [{description: 'CSV', accept: {'text/csv': ['.csv']}}]});
          await idb(true, fileHandle).catch(() => {});
        }
        sb.textContent = 'Save to another file…'; dirty = true; await flush();
      } catch (err) { if (err && err.name !== 'AbortError') setStatus(false, 'NOT saved: ' + err.message); }
    };
  } else flush();
}
window.addEventListener('resize', draw);
draw();
</script></body></html>
"""


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="python -m ephys_core.review")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_s = sub.add_parser("serve", help="serve a folder so review pages save labels to disk")
    a_s.add_argument("root", nargs="?", default=".")
    a_s.add_argument("--port", type=int, default=8765)
    a_r = sub.add_parser("refresh", help="rewrite every review page's index.html from the current template")
    a_r.add_argument("root")
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a.root, a.port)
    else:
        for pg in refresh_pages(a.root):
            print(pg)
