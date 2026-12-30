"""Clips: chosen periods of a recording, cut out as raw data and as a figure for a paper.

A *recipe* (a plain dict, so it can be saved, versioned and run again) says which periods and what goes
with them::

    recipe = {
        "clips": [{"name": "ripple 1", "t0": 109.87, "t1": 110.07, "zero": 109.97}],   # s, recording clock
        "channels": "kind:headstage",          # or "A_CH8,A_CH4", a list, "all", "unit:uV"
        "order": "depth",                       # shallow to deep; "recorded" keeps the file's order
        "layers": [{"analysis": "filtered", "channels": "A_CH8", "params": {"low_hz": 150, "high_hz": 250}},
                   {"analysis": "csd_map"}],    # anything in ephys_core.analysis.REGISTRY
        "streams": [{"stream": "IMUStream-A", "channels": "all"}],     # another stream of the same recording
        "events": ["TTL3 on"], "detections": ["swr_nss"], "spikes": "units",
        "marks": {"confirmed": [{"start": 109.95, "end": 110.0, "peak": 109.97}]},     # your own events
        "bad": ["A_CH21"],                      # beside those flagged in the viewer: interpolated in the CSD
        "labels": {"TTL3 on": "LED"},           # what the figure's legend calls an event set
    }
    out = export(ts, recipe, "fig2", formats=("npz", "csv", "svg"))

A band-pass layer in the ripple band (80-400 Hz) also gets what a ripple detector sees, drawn over the filtered trace
with the thresholds and where they are crossed: the normalised squared signal (NSS, as in ``swr_nss``) in SDs, against
its low and high threshold, and the Hilbert envelope (the root of the ripple power) on the trace's own scale, against
the mean power. Mean and SD are those of the whole recording. The envelope's crossings are marked around its highest
point inside each event of the clip, or in the clip when it holds none. ``"detect": False`` in the layer turns all this
off, ``"detect": {"low_sd": 2, "high_sd": 5, "smooth_ms": 8.8}`` changes it. The layer's own band and order are used, so
the NSS is the detector's only when those match its settings (120-200 Hz, order 3 by default).

The raw samples are the ones in the file (every channel in its physical unit, no filter, no
decimation) unless ``resample_hz`` asks for a lower rate, in which case an anti-alias low-pass runs
first. "Raw" means as recorded: processors upstream of the Record Node (a notch, a common average)
are already in it, and ``clips.json`` lists them. Layers are computed on the clip plus the same padding
the viewer uses, then cut, so filter edges fall outside the clip and the numbers match the screen.
Spectra are the exception: they are computed on the clip alone.

``export`` writes one data file per clip and format, one figure with the clips side by side, and
``clips.json``: the recipe, the recording, channel units and gaps, which ``export`` accepts back.
"""

from __future__ import annotations

import csv
import io as _io
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from . import analysis as _an
from . import channels as _chan
from . import detect as _det
from . import swr as _swr
from .io import TimeSeries, load as _load
from .probe import auto_probe, depth_order
from .signal import decimate_minmax, lowpass

DATA_FORMATS = ("npz", "csv", "mat")
FIGURE_FORMATS = ("svg", "pdf", "png")
MAX_VALUES = 300_000_000          # samples x channels in one clip: above this it is a copy of the recording, not a clip
FIGURE_MAX_CLIPS = 12
DETECT = {"low_sd": 2.0, "high_sd": 5.0, "smooth_ms": _swr.NSS_SMOOTH_MS}
RIPPLE_HZ = (80.0, 400.0)         # a band-pass inside this gets the detection curves unless its layer says otherwise
CURVES = {"nss": "NSS", "envelope": "Hilbert envelope"}
FIGURE = {"width_mm": 180.0, "height_mm": 0.0, "font_pt": 7.0, "line_pt": 0.5, "gain": 1.0, "scale_bars": True}
RECIPE = {"clips": [], "channels": "kind:headstage", "order": "recorded", "skip_bad": True, "bad": [], "resample_hz": 0.0,
          "layers": [], "streams": [], "events": [], "detections": [], "spikes": "", "marks": {}, "labels": {}, "figure": FIGURE}


# ---------------------------------------------------------------------------
# Recipe
# ---------------------------------------------------------------------------

def normalise(ts: TimeSeries, recipe: dict) -> dict:
    """The recipe with defaults filled in, checked, and its clips inside the recording."""
    unknown = set(recipe) - set(RECIPE)
    if unknown:
        raise ValueError(f"unknown recipe keys {sorted(unknown)}; known: {sorted(RECIPE)}")
    r = {**RECIPE, **recipe}
    r["figure"] = {**FIGURE, **(recipe.get("figure") or {})}
    unknown = set(r["figure"]) - set(FIGURE)
    if unknown:
        raise ValueError(f"unknown figure settings {sorted(unknown)}; known: {sorted(FIGURE)}")
    if r["order"] not in ("recorded", "depth"):
        raise ValueError("order must be 'recorded' or 'depth'")
    if r["spikes"] not in ("", "spikes", "units"):
        raise ValueError("spikes must be '', 'spikes' or 'units'")
    r["resample_hz"] = max(float(r["resample_hz"] or 0), 0.0)
    if not ts.n:
        raise ValueError("the recording is empty")
    first, last = float(ts.t[0]), float(ts.t[-1])
    clips, used = [], set()
    for i, c in enumerate(r["clips"]):
        a, b = sorted((float(c["t0"]), float(c["t1"])))
        a, b = max(a, first), min(b, last)
        if not b > a:
            raise ValueError(f"clip {c.get('name') or i + 1} is outside the recording ({first:g}-{last:g} s)")
        name = str(c.get("name") or f"clip {i + 1}").strip()
        stem, k = _slug(name), 2
        while stem.lower() in used:                # two clips never write to the same file, on any file system
            stem, k = f"{_slug(name)}_{k}", k + 1
        used.add(stem.lower())
        zero = c.get("zero")
        clips.append({"name": name, "file": stem, "t0": a, "t1": b, "zero": a if zero is None else float(zero),
                      "on": bool(c.get("on", True))})
    r["clips"] = clips
    ts.select(r["channels"])
    if r["bad"]:
        r["bad"] = ts.select(r["bad"])
    for layer in r["layers"]:
        if layer.get("analysis") not in _an.REGISTRY:
            raise KeyError(f"unknown analysis {layer.get('analysis')!r}")
        if layer.get("place", "panel") not in ("panel", "overlay"):
            raise ValueError("a layer's place is 'panel' or 'overlay'")
        if layer.get("channels"):
            ts.select(layer["channels"])
        detect_settings(layer)
    return r


def detect_settings(layer: dict) -> dict | None:
    """The thresholds and smoothing of a layer's NSS and Hilbert-envelope curves, or None when it has none."""
    d = layer.get("detect")
    if layer.get("analysis") != "filtered" or layer.get("place", "panel") != "panel":
        if d:
            raise ValueError("detection curves go with a band-pass filter ('filtered') in its own panel")
        return None
    if d is False:
        return None
    if d is None:
        p = _an.REGISTRY["filtered"].coerce(layer.get("params") or {})
        if not (RIPPLE_HZ[0] <= p["low_hz"] < p["high_hz"] <= RIPPLE_HZ[1]):
            return None
    if d is not None and d is not True and not isinstance(d, dict):
        raise ValueError("a layer's detect is true, false or {low_sd, high_sd, smooth_ms}")
    d = d if isinstance(d, dict) else {}
    if set(d) - set(DETECT):
        raise ValueError(f"unknown detect settings {sorted(set(d) - set(DETECT))}; known: {sorted(DETECT)}")
    out = {k: float(d.get(k, v)) for k, v in DETECT.items()}
    if not (0 < out["low_sd"] <= out["high_sd"] and out["smooth_ms"] >= 0):
        raise ValueError("detect needs 0 < low_sd <= high_sd and smooth_ms >= 0")
    return out


def around(events: Iterable[dict], pre_ms: float = 100.0, post_ms: float = 100.0, align: str = "peak",
           name: str = "event") -> list[dict]:
    """One clip per event, from ``pre_ms`` before to ``post_ms`` after its ``align`` time, which is time 0."""
    if pre_ms < 0 or post_ms < 0 or pre_ms + post_ms <= 0:
        raise ValueError("the window around each event needs a positive length")
    out = []
    for e in events:
        z = float(e.get(align, e.get("peak", e["start"])))
        out.append({"name": f"{name} {z:.3f}", "t0": z - pre_ms / 1e3, "t1": z + post_ms / 1e3, "zero": z})
    return out


def read_events(source: str | Path | _io.TextIOBase, label: str | None = "yes") -> list[dict]:
    """Events from a CSV such as a review page's label export: ``{start, end, peak, label, id}``.

    The peak is ``peak`` / ``peak_t`` / ``hb_peak`` / ``t``, the extent ``start``-``end``, or ``hb_start``-``hb_end``
    on rows that have none (events only the online detector found). ``label`` keeps the rows with that label when
    the file has a ``label`` column; None or "" keeps all. Lines starting with # are skipped."""
    if hasattr(source, "read"):
        text = source.read()
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    rows = csv.DictReader(ln for ln in text.lstrip("\ufeff").splitlines() if ln.strip() and not ln.startswith("#"))
    if not rows.fieldnames or not {"t", "peak", "peak_t", "start", "hb_peak", "hb_start"} & set(rows.fieldnames):
        raise ValueError(f"no event time column (t, peak, peak_t, start) in the header: {rows.fieldnames}")

    def num(row, *keys):
        for k in keys:
            try:
                v = float(row.get(k) or "nan")
            except ValueError:
                continue
            if np.isfinite(v):
                return v
        return None

    out = []
    for row in rows:
        if label and "label" in rows.fieldnames and (row["label"] or "").strip().lower() != label.lower():
            continue
        a, b = num(row, "start"), num(row, "end")
        if a is None or b is None:                 # never mix the two extents
            a, b = num(row, "hb_start"), num(row, "hb_end")
        p = num(row, "peak", "peak_t", "hb_peak", "t")
        if p is None:
            p = a
        if p is None:
            continue
        out.append({"start": p if a is None or b is None else a, "end": p if a is None or b is None else b, "peak": p,
                    "label": (row.get("label") or "").strip(), "id": (row.get("id") or "").strip()})
    return sorted(out, key=lambda e: e["peak"])


# ---------------------------------------------------------------------------
# Cutting
# ---------------------------------------------------------------------------

@dataclass
class Clip:
    name: str
    file: str
    t0: float
    t1: float
    zero: float
    t: np.ndarray                               # (n,) s on the recording clock
    raw: np.ndarray                             # (n, channels) float32, physical units
    channels: list[str]
    units: list[str]
    fs: float | None
    layers: list[dict] = field(default_factory=list)    # {key, label, place, channel, unit, domain, xlabel, ylabel, traces}
    streams: list[dict] = field(default_factory=list)   # {key, stream, t, data, channels, units, fs}
    events: list[dict] = field(default_factory=list)    # {set, start, end, peak, label}; times on the recording clock
    spikes: list[dict] = field(default_factory=list)    # {group, times}
    gaps: list[list[float]] = field(default_factory=list)   # samples the acquisition dropped: [last before, first after]
    left_out: list[str] = field(default_factory=list)   # bad channels a group choice skipped
    bad: list[str] = field(default_factory=list)        # every channel treated as bad (a CSD interpolates them)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("._") or "clip"


def _cut(ts: TimeSeries, t0: float, t1: float, names: list[str], resample_hz: float = 0.0):
    """(t, data, fs, gaps): the samples from t0 up to, not including, t1, as recorded or low-passed and decimated.
    Both ends go to the nearest sample, so periods of one length give the same number of samples."""
    lo, hi = int(ts.index_of(t0)), int(ts.index_of(t1))
    if t1 >= ts.t[-1]:
        hi = ts.n
    if hi <= lo:
        raise ValueError(f"no samples between {t0:g} and {t1:g} s")
    if (hi - lo) * len(names) > MAX_VALUES:
        raise ValueError(f"{t1 - t0:.0f} s of {len(names)} channels is too much for one clip; "
                         "shorten it, choose fewer channels, or split it")
    t, fs = ts.t[lo:hi], ts.fs
    q = max(int(ts.fs // resample_hz), 1) if ts.fs and resample_hz > 0 else 1
    if q > 1:
        a, b = _an.padded_bounds(ts, t0, t1)
        y = lowpass(ts.block(a, b, names), ts.fs, 0.4 * ts.fs / q, axis=0)[lo - a:hi - a:q]
        fs = ts.fs / q
    else:
        y = ts.block(lo, hi, names)
    gaps = []
    if ts.fs and t.size > 1:
        j = np.flatnonzero(np.diff(t) > 1.5 / ts.fs)
        gaps = [[float(t[i]), float(t[i + 1])] for i in j]
    return t[::q].copy(), y.astype(np.float32), fs, gaps


def _trim(tr: _an.Trace, t0: float, t1: float) -> _an.Trace:
    x = np.asarray(tr.x, dtype=float)
    k = (x >= t0) & (x <= t1)
    return _an.Trace(tr.name, x[k], None if tr.y is None else np.asarray(tr.y)[k], tr.kind, tr.f,
                     None if tr.z is None else np.asarray(tr.z)[:, k], tr.zlabel, tr.log_f, tr.row_labels, tr.cmap)


def _layer(ts: TimeSeries, spec: dict, key: str, channel: str, t0: float, t1: float, layout: dict | None) -> dict:
    """One analysis on one channel, for the clip whose first and last samples are at ``t0`` and ``t1``."""
    an = _an.REGISTRY[spec["analysis"]]
    params = an.coerce(spec.get("params") or {})
    kw = {**params, "layout": layout} if an.wants_layout else params
    lo, hi = _an.padded_bounds(ts, t0, t1)
    res = an.fn(ts.window(ts.t[lo], ts.t[hi - 1]), channel, **kw)
    if res.domain == "time":
        half = 0.5 / ts.fs if ts.fs else 0.0
        traces = [_trim(tr, t0 - half, t1 + half) for tr in res.traces]
    else:                                          # a spectrum describes the clip, not its surroundings
        res = an.fn(ts.window(t0, t1), channel, **kw)
        traces = res.traces
    return {"key": key, "analysis": an.name, "label": spec.get("label") or an.label, "params": params, "place": spec.get("place", "panel"),
            "curves": detect_settings(spec), "channel": None if an.multichannel else channel, "unit": ts.unit(channel), "domain": res.domain,
            "xlabel": res.xlabel, "ylabel": res.ylabel, "traces": traces}


def _add_curves(ts: TimeSeries, la: dict, d: dict, clip: "Clip") -> None:
    """The layer's NSS and Hilbert envelope for one clip, and where they cross their thresholds, as further traces."""
    p, ch, t0, t1 = la["params"], la["channel"], float(clip.t[0]), float(clip.t[-1])
    c = _swr.ripple_curves(ts, ch, p["low_hz"], p["high_hz"], p["order"], d["smooth_ms"])
    lo, hi = np.searchsorted(c["t"], [t0, t1])
    k = slice(max(lo - 1, 0), min(hi + 2, c["t"].size))      # one sample past each edge, so the curve reaches it
    level = c["stats"]["envelope_level"]
    windows = [(max(e["start"], t0), min(e["end"], t1)) for e in clip.events if e["end"] > e["start"]] or [(t0, t1)]
    found = {"nss": _swr.nss_crossings(c["t"], c["nss"], d["low_sd"], d["high_sd"]),
             "envelope": _swr.power_bounds(c["t"], c["envelope"], level, windows)}
    marks = []                                     # (curve, level, times), what the figure draws
    for key, name in CURVES.items():
        unit = "SD" if key == "nss" else la["unit"]
        la["traces"].append(_an.Trace(f"{ch} {name} ({unit})", c["t"][k], c[key][k], "curve"))
        for what, x in found[key].items():
            at = d["high_sd" if what.startswith("high") else "low_sd"] if key == "nss" else level
            x = x[(x >= t0) & (x <= t1)]
            marks.append((key, at, x))
            la["traces"].append(_an.Trace(f"{ch} {name} {'rises' if what.endswith('up') else 'falls'} through "
                                          + (f"{_num(at)} SD" if key == "nss" else "mean power"), x, None, "events"))
    la["detect"] = {**d, **c["stats"], "marks": marks}


def _within(events: Iterable[dict], name: str, t0: float, t1: float) -> list[dict]:
    out = []
    for e in events:
        a = float(e.get("start", e.get("peak")))
        b = float(e.get("end", a))
        if (a < t1 and b > t0) or (a == b and t0 <= a <= t1):      # an extent that only touches the edge is outside
            out.append({"set": name, "start": a, "end": b, "peak": float(e.get("peak", a)), "label": str(e.get("label", ""))})
    return out


def extract(ts: TimeSeries, recipe: dict, *, layout: dict | None = None, event_sets: dict[str, dict] | None = None,
            only: Callable[[dict], bool] | None = None, progress: Callable[[float, str], None] | None = None) -> list[Clip]:
    """Cut every clip of the recipe that is switched on. ``layout`` (probe geometry) and ``event_sets`` (detection
    results by name) are looked up beside the recording when not given."""
    r = normalise(ts, recipe)
    if layout is None:
        layout = probe_layout(ts)
    layout = {**layout, "bad": list(dict.fromkeys([*(layout.get("bad") or []), *r["bad"]]))}
    bad = set(layout["bad"])
    if r["detections"] and event_sets is None:
        event_sets = {**_det.load_results(ts), **_det.online_detections(ts, _det.load_pulse_settings(ts).get("merge_ms", 0.0))}
    names, left_out = ts.select(r["channels"]), []
    grouped = isinstance(r["channels"], str) and (":" in r["channels"] and r["channels"].split(":")[0] in ("kind", "unit")
                                                  or r["channels"].strip() in ("", "all", "*"))
    if r["skip_bad"] and grouped and bad:          # a contact named by hand is always kept
        left_out = [n for n in names if n in bad]
        names = [n for n in names if n not in bad]
    if not names:
        raise ValueError("no channels left to export")
    if r["order"] == "depth":
        names = depth_order(names, layout)
    for d in r["detections"]:
        if d not in event_sets:
            raise KeyError(f"no event set {d!r}; saved: {sorted(event_sets)}")
    for e in r["events"]:
        if e not in ts.events:
            raise KeyError(f"no recorded event {e!r}; this recording has {sorted(ts.events)}")
    src = None
    if r["spikes"]:
        from .phase import spike_source
        src = spike_source(ts, r["spikes"])
    others = []
    for s in r["streams"]:
        o = _load(ts.source, stream=s["stream"])
        others.append((s["stream"], o, o.select(s.get("channels") or "all")))
    todo = [c for c in r["clips"] if c["on"] and (only is None or only(c))]
    if not todo:
        raise ValueError("no clips selected")
    out = []
    for i, c in enumerate(todo):
        if progress:
            progress(i / len(todo), c["name"])
        t0, t1 = c["t0"], c["t1"]
        t, raw, fs, gaps = _cut(ts, t0, t1, names, r["resample_hz"])
        clip = Clip(c["name"], c["file"], t0, t1, c["zero"], t, raw, names, [ts.unit(n) for n in names], fs, gaps=gaps, left_out=left_out, bad=sorted(bad))
        for k, spec in enumerate(r["layers"], 1):
            multi = _an.REGISTRY[spec["analysis"]].multichannel
            want = ts.select(spec["channels"]) if spec.get("channels") else names
            for ch in (want[:1] if multi else want):
                clip.layers.append(_layer(ts, spec, f"layer{k}", ch, float(t[0]), float(t[-1]), layout))
        for name, o, chans in others:
            a, b = float(o.t[0]), float(o.t[-1])
            if t1 < a or t0 > b:
                raise ValueError(f"{name} has no samples in clip {c['name']}: it runs from {a:g} to {b:g} s")
            st, sd, sfs, _ = _cut(o, t0, t1, chans)
            clip.streams.append({"key": _slug(name).replace("-", "_").replace(".", "_"), "stream": name, "t": st, "data": sd,
                                 "channels": chans, "units": [o.unit(n) for n in chans], "fs": sfs})
        for e in r["events"]:
            lab = ts.event_labels.get(e) or [""] * len(ts.events[e])
            clip.events += _within(({"start": x, "label": s} for x, s in zip(ts.events[e], lab)), e, t0, t1)
        for d in r["detections"]:
            clip.events += _within(event_sets[d]["events"], d, t0, t1)
        for m, evs in (r["marks"] or {}).items():
            clip.events += _within(evs, m, t0, t1)
        for la in clip.layers:                     # after the events: the envelope is read around them
            d = la.pop("curves")
            if d:
                _add_curves(ts, la, d, clip)
        if src is not None:
            k = (src["times"] >= t0) & (src["times"] <= t1)
            for g in range(len(src["names"])):     # silent groups stay, so rows match between clips
                clip.spikes.append({"group": src["names"][g], "times": np.sort(src["times"][k & (src["group"] == g)])})
        out.append(clip)
    return out


def probe_layout(ts: TimeSeries) -> dict:
    """Probe geometry joined with the channels, bad contacts listed, as the viewer uses it."""
    probe = auto_probe(ts.source if ts.lazy else None, len(ts.headstage_channels()) or ts.n_channels)
    lay = probe.layout(ts.names, ts.channel_info, ts.units) if probe else {"contacts": []}
    lay["bad"] = _chan.effective_bad(_chan.load(ts))
    return lay


# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------

def _line_groups(clip: Clip) -> list[tuple[str, str, np.ndarray, np.ndarray, list[str]]]:
    """(key, x name, x, columns, names): the line traces of each layer on a shared x axis."""
    groups: dict[tuple, list] = {}
    for la in clip.layers:
        for tr in la["traces"]:
            if tr.kind in ("line", "curve") and tr.y is not None:
                x = np.asarray(tr.x, float)
                k = (la["key"], la["domain"], x.size, float(x[0]) if x.size else 0.0, float(x[-1]) if x.size else 0.0)
                name = tr.name if not la["channel"] or la["channel"] in tr.name else f"{la['channel']} {tr.name}"
                groups.setdefault(k, []).append((x, np.asarray(tr.y, float), name))
    out, seen = [], {}
    for k, items in groups.items():
        seen[k[0]] = seen.get(k[0], 0) + 1
        key = k[0] if seen[k[0]] == 1 else f"{k[0]}_{seen[k[0]]}"      # traces on another time base
        out.append((key, "t" if k[1] == "time" else "f", items[0][0], np.column_stack([y for _, y, _ in items]), [n for *_, n in items]))
    return out


def _images(clip: Clip) -> list[tuple[str, dict, _an.Trace]]:
    out, seen = [], {}
    for la in clip.layers:
        for tr in la["traces"]:
            if tr.kind == "image":
                seen[la["key"]] = seen.get(la["key"], 0) + 1
                n = seen[la["key"]]
                out.append((f"{la['key']}_map" + (f"_{n}" if n > 1 else ""), la, tr))
    return out


def _event_rows(clip: Clip) -> list[dict]:
    rows = list(clip.events)
    for la in clip.layers:                         # events an analysis finds, e.g. threshold crossings
        for tr in la["traces"]:
            if tr.kind == "events":
                rows += [{"set": f"{la['key']} {tr.name}", "start": float(x), "end": float(x), "peak": float(x), "label": ""} for x in tr.x]
    return rows


def arrays(clip: Clip) -> dict[str, Any]:
    """Everything in the clip as named arrays (what the .npz and .mat files hold). Times are seconds on the
    recording clock; subtract ``zero`` for time relative to the clip's reference."""
    d: dict[str, Any] = {"t": clip.t, "raw": clip.raw, "channels": clip.channels, "units": clip.units,
                         "fs": float(clip.fs or 0), "zero": clip.zero, "t0": clip.t0, "t1": clip.t1, "name": clip.name}
    for key, xn, x, y, names in _line_groups(clip):
        d.update({f"{key}_{xn}": x, f"{key}_y": y.astype(np.float32), f"{key}_names": names})
    for key, la, tr in _images(clip):
        d.update({f"{key}_t": np.asarray(tr.x, float), f"{key}_f": np.asarray(tr.f, float), f"{key}_z": np.asarray(tr.z, np.float32),
                  f"{key}_unit": tr.zlabel, f"{key}_channel": la["channel"] or ""})
        if tr.row_labels:
            d[f"{key}_rows"] = list(tr.row_labels)
    for s in clip.streams:
        d.update({f"{s['key']}_t": s["t"], f"{s['key']}_y": s["data"], f"{s['key']}_names": s["channels"], f"{s['key']}_units": s["units"]})
    ev = _event_rows(clip)
    if ev:
        d.update({"events_set": [e["set"] for e in ev], "events_label": [e["label"] for e in ev],
                  **{f"events_{k}": np.array([e[k] for e in ev], float) for k in ("start", "end", "peak")}})
    if clip.spikes:
        d["spikes_t"] = np.concatenate([s["times"] for s in clip.spikes])
        d["spikes_group"] = np.repeat(np.arange(1, len(clip.spikes) + 1), [s["times"].size for s in clip.spikes])   # 1-based, as in MATLAB
        d["spikes_names"] = [s["group"] for s in clip.spikes]
    if clip.gaps:
        d["gaps"] = np.array(clip.gaps, float)
    return d


def _write_csv(path: Path, x: np.ndarray, y: np.ndarray, header: list[str], zero: float | None) -> None:
    cols, head, fmt = [x], header, ["%.7f"]
    if zero is not None:
        cols, head, fmt = [x, x - zero], [header[0], "rel_s", *header[1:]], ["%.7f", "%.7f"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(head)
        np.savetxt(fh, np.column_stack([*cols, y]), delimiter=",", fmt=fmt + ["%.7g"] * y.shape[1])


def write_data(clip: Clip, out_dir: Path, fmt: str) -> list[Path]:
    """One clip as ``.npz``, ``.mat`` (names as cell arrays) or a set of ``.csv`` files."""
    stem = out_dir / clip.file
    if fmt == "npz":
        p = Path(f"{stem}.npz")
        np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays(clip).items()})
        return [p]
    if fmt == "mat":
        from scipy.io import savemat
        p = Path(f"{stem}.mat")
        savemat(p, {k: np.array(v, dtype=object) if isinstance(v, list) else v for k, v in arrays(clip).items()},
                long_field_names=True, oned_as="column", do_compression=True)
        return [p]
    if fmt != "csv":
        raise ValueError(f"unknown data format {fmt!r}")
    out = [Path(f"{stem}_raw.csv")]
    unit = lambda n, u: f"{n} ({u})" if u else n
    _write_csv(out[0], clip.t, clip.raw, ["time_s", *map(unit, clip.channels, clip.units)], clip.zero)
    for key, xn, x, y, names in _line_groups(clip):
        out.append(Path(f"{stem}_{key}.csv"))
        _write_csv(out[-1], x, y, ["time_s" if xn == "t" else "frequency_hz", *names], clip.zero if xn == "t" else None)
    for key, _, tr in _images(clip):
        out.append(Path(f"{stem}_{key}.csv"))
        rows = tr.row_labels or [f"{v:g} Hz" for v in tr.f]
        _write_csv(out[-1], np.asarray(tr.x, float), np.asarray(tr.z, float).T, ["time_s", *rows], clip.zero)
    for s in clip.streams:
        out.append(Path(f"{stem}_{s['key']}.csv"))
        _write_csv(out[-1], s["t"], s["data"], ["time_s", *map(unit, s["channels"], s["units"])], clip.zero)
    ev = _event_rows(clip)
    if ev:
        out.append(Path(f"{stem}_events.csv"))
        with open(out[-1], "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["set", "start", "end", "peak", "label"])
            w.writeheader()
            w.writerows(ev)
    if clip.spikes:
        out.append(Path(f"{stem}_spikes.csv"))
        with open(out[-1], "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "time_s", "rel_s"])
            w.writerows([s["group"], f"{x:.7f}", f"{x - clip.zero:.7f}"] for s in clip.spikes for x in s["times"])
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

INK, MUTED = "#1a1a1a", "#6b6b66"
# categorical hues told apart with colour-blind vision: layers take them from the front, event sets from the back
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CURVE_COLOUR = {"nss": SERIES[1], "envelope": SERIES[2]}
CURVE_MARK = {"nss": "o", "envelope": "D"}
_RENDER = threading.Lock()                       # rcParams are global to the process


def _nice(v: float) -> float:
    """The largest 1, 2 or 5 x 10^n that is not above ``v``."""
    if not v > 0:
        return 1.0
    p = 10.0 ** np.floor(np.log10(v))
    return float(p * max(m for m in (1, 2, 5) if m <= v / p + 1e-9))


def _mu(unit: str) -> str:
    return "µV" if unit == "uV" else unit


def _num(v: float) -> str:
    return f"{v:.6g}"


def _short_names(sets: list[str], labels: dict[str, str] | None) -> dict[str, str]:
    """Legend names: the given ones, else the set's own without the stream and Record Node an Open Ephys line carries,
    as long as that leaves them distinct."""
    short = {s: re.sub(r" \S*Stream\S*(?= TTL)| \(Record Node \d+\)$", "", s) for s in sets}
    out = {s: v if list(short.values()).count(v) == 1 else s for s, v in short.items()}
    return {s: str((labels or {}).get(s) or out[s]) for s in sets}


def figure(clips: list[Clip], style: dict | None = None, labels: dict[str, str] | None = None):
    """The clips side by side as a matplotlib Figure: the raw traces (overlays on top of them at the same scale), then
    one row per layer and stream. Every row shares its scale across the clips and a second is equally long in each, so
    they can be compared. Traces keep the extremes of every pixel, not every sample; the data files hold them all."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    st = {**FIGURE, **(style or {})}
    if not clips:
        raise ValueError("no clips to draw")
    if len(clips) > FIGURE_MAX_CLIPS:
        raise ValueError(f"a figure takes at most {FIGURE_MAX_CLIPS} clips side by side; {len(clips)} are selected")
    with mpl.rc_context(_rc(st)):
        return _draw(clips, st, Figure, labels)


def _rc(st: dict) -> dict:
    pt = float(st["font_pt"])
    return {"font.size": pt, "axes.titlesize": pt, "axes.labelsize": pt, "xtick.labelsize": pt, "ytick.labelsize": pt,
            "legend.fontsize": pt, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
            "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
            "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}


def _draw(clips: list[Clip], st: dict, Figure, labels: dict[str, str] | None = None):
    ref = clips[0]
    longest = max(c.t1 - c.t0 for c in clips)
    k, tunit = (1e3, "ms") if longest <= 2.0 else (1.0, "s")
    bars, line = bool(st["scale_bars"]), float(st["line_pt"])
    width = float(st["width_mm"]) / 25.4
    max_pts = max(int(width * 1200 / len(clips)), 400)

    # rows: raw first, then one per layer (all its channels), one per stream and unit, spikes last
    keys = list(dict.fromkeys(la["key"] for la in ref.layers))
    curves = any(la.get("detect") for la in ref.layers)
    free = [x for x in SERIES if not curves or x not in CURVE_COLOUR.values()]
    colour = {key: free[i % len(free)] for i, key in enumerate(keys)}
    sets = list(dict.fromkeys(e["set"] for c in clips for e in c.events))
    ev_colour = {s: SERIES[::-1][i % len(SERIES)] for i, s in enumerate(sets)}
    shown = _short_names(sets, labels)
    rows: list[dict] = [{"kind": "raw", "n": len(ref.channels)}]
    overlays = []
    for key in keys:
        las = [la for la in ref.layers if la["key"] == key]
        lines = any(tr.kind == "line" for la in las for tr in la["traces"])
        images = any(tr.kind == "image" for la in las for tr in la["traces"])
        if las[0]["place"] == "overlay" and lines and not images and las[0]["domain"] == "time" and all(la["channel"] in ref.channels for la in las):
            overlays.append(key)
        elif images:
            rows += [{"kind": "image", "key": key, "i": i, "n": 1} for i in range(len(las))]
        elif las[0]["domain"] != "time":
            rows.append({"kind": "spectrum", "key": key, "n": len(las)})
        elif lines:
            rows.append({"kind": "lines", "key": key, "n": len(las), "detect": bool(las[0].get("detect"))})
    for j, s in enumerate(ref.streams):
        for u in dict.fromkeys(s["units"]):
            rows.append({"kind": "stream", "i": j, "unit": u, "n": 1})
    if ref.spikes:
        rows.append({"kind": "spikes", "n": len(ref.spikes)})

    def inches(r):
        if r.get("detect"):
            return 1.15 if r["n"] == 1 else 0.6 * r["n"]
        if r["kind"] in ("raw", "lines"):
            return max(0.55, 0.16 * r["n"]) if r["n"] > 1 else 0.6
        return {"image": 0.9, "spectrum": 0.9, "stream": 0.6}.get(r["kind"]) or max(0.35, 0.06 * r["n"])

    heights = [inches(r) for r in rows]
    height = float(st["height_mm"]) / 25.4 or sum(heights) + 0.25 * len(rows) + 0.45
    fig = Figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    axes = fig.subplots(len(rows), len(clips), squeeze=False,
                        gridspec_kw={"height_ratios": heights, "width_ratios": [c.t1 - c.t0 for c in clips]})
    rel = lambda c, x: (np.asarray(x, float) - c.zero) * k
    last_time = max(i for i, r in enumerate(rows) if r["kind"] != "spectrum")

    for ri, r in enumerate(rows):
        lanes = None
        if r["kind"] == "raw":
            unit = ref.units[0]
            lanes = [[(ch, u, [(c.t, c.raw[:, j], INK, _median(c.raw[:, j]))]
                       + [x for la in c.layers if la["key"] in overlays and la["channel"] == ch for x in _coloured(la, [colour[la["key"]]])])
                      for j, (ch, u) in enumerate(zip(c.channels, c.units))] for c in clips]
            title = ""
        elif r["kind"] == "lines":
            pick = [[la for la in c.layers if la["key"] == r["key"]] for c in clips]
            unit = pick[0][0]["ylabel"] or pick[0][0]["unit"]
            lanes = [[(la["channel"] or "", unit, _coloured(la, [colour[r["key"]], INK, MUTED])) for la in p] for p in pick]
            title = _layer_title(pick[0][0])
        if lanes is not None:
            detect = bool(r.get("detect"))
            step = _lanes(axes[ri], clips, lanes, unit, rel, st, max_pts, line, bars, detect)
            if detect:
                _curves(axes[ri], pick, step, rel, clips, line)
        for ci, c in enumerate(clips):
            ax = axes[ri][ci]
            if r["kind"] == "image":
                la = [x for x in c.layers if x["key"] == r["key"]][r["i"]]
                title = _layer_title(la)
            elif r["kind"] == "spectrum":
                for m, la in enumerate(x for x in c.layers if x["key"] == r["key"]):
                    for tr in la["traces"]:
                        ax.plot(tr.x, tr.y, lw=line, color=SERIES[m % len(SERIES)], label=la["channel"])
                ax.set_xlabel(la["xlabel"])
                if ci == 0:
                    ax.set_ylabel(la["ylabel"])
                    if r["n"] > 1:
                        ax.legend(frameon=False, handlelength=1)
                title = _layer_title({**la, "channel": la["channel"] if r["n"] == 1 else None})
            elif r["kind"] == "stream":
                s = c.streams[r["i"]]
                idx = [j for j, u in enumerate(s["units"]) if u == r["unit"]]
                for m, j in enumerate(idx):
                    ax.plot(rel(c, s["t"]), s["data"][:, j], lw=line, color=SERIES[m % len(SERIES)], ls="-" if m < len(SERIES) else "--",
                            label=s["channels"][j])
                if ci == 0:
                    ax.set_ylabel(_mu(r["unit"]) or "a.u.")
                if ci == len(clips) - 1 and len(idx) > 1:
                    ax.legend(frameon=False, handlelength=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
                title = s["stream"] if len(idx) > 1 else f"{s['stream']} {s['channels'][idx[0]]}"
            elif r["kind"] == "spikes":
                ax.eventplot([rel(c, s["times"]) for s in c.spikes], lineoffsets=range(len(c.spikes)), linelengths=0.8, linewidths=line, colors=INK)
                ax.set_ylim(len(c.spikes) - 0.5, -0.5)
                ax.set_yticks(range(len(c.spikes)) if ci == 0 and len(c.spikes) <= 40 else [], [s["group"] for s in c.spikes] if ci == 0 and len(c.spikes) <= 40 else [])
                title = "spikes"
            if ri == 0:
                ax.set_title(c.name)
            elif ci == 0 and title:
                ax.set_title(title, loc="left", color=MUTED, pad=4)
        if r["kind"] == "image":
            _image_row(fig, axes[ri], clips, r, rel)
        elif r["kind"] in ("stream", "spectrum"):      # one scale across the clips
            lim = [a.get_ylim() for a in axes[ri]]
            for a in axes[ri]:
                a.set_ylim(min(x[0] for x in lim), max(x[1] for x in lim))
        for ci, c in enumerate(clips):
            ax = axes[ri][ci]
            if ci and r["kind"] != "spikes":
                ax.tick_params(labelleft=False)
            if r["kind"] == "spectrum":
                continue
            ax.set_xlim(*rel(c, [c.t0, c.t1]))
            for e in c.events:
                col = ev_colour[e["set"]]
                if e["end"] > e["start"]:
                    span = rel(c, [max(e["start"], c.t0), min(e["end"], c.t1)])
                    if r["kind"] == "image":           # a wash would change the map's colours: a bar above it instead
                        ax.plot(span, [1.02, 1.02], color=col, alpha=0.6, lw=1.5, transform=ax.get_xaxis_transform(), clip_on=False, solid_capstyle="butt")
                    else:
                        ax.axvspan(*span, color=col, alpha=0.15, lw=0, zorder=0)
                elif c.t0 <= e["start"] <= c.t1:
                    ax.axvline(float(rel(c, e["start"])), color=col, lw=0.6, ls=(0, (3, 2)), zorder=1)
            if bars or ri != last_time:
                ax.tick_params(bottom=False, labelbottom=False)
                ax.spines["bottom"].set_visible(False)
            else:
                ax.set_xlabel(f"time ({tunit})")
    if bars:                                        # one time bar: a second is equally long in every column
        ax = axes[last_time][-1]
        n = _nice(0.4 * min(c.t1 - c.t0 for c in clips) * k)
        x1 = ax.get_xlim()[1]
        trans = ax.get_xaxis_transform()
        ax.plot([x1 - n, x1], [-0.06, -0.06], color=INK, lw=1.0, transform=trans, clip_on=False, solid_capstyle="butt")
        ax.annotate(f"{_num(n)} {tunit}", (x1 - n / 2, -0.06), xycoords=trans, xytext=(0, -2), textcoords="offset points", ha="center", va="top",
                    annotation_clip=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    label = {la["key"]: _layer_title({**la, "channel": None}) for la in ref.layers}
    handles = [Line2D([], [], color=colour[key], lw=1, label=label[key]) for key in overlays]
    if curves:
        d = next(la["detect"] for la in ref.layers if la.get("detect"))
        dash = {"nss": ((0, (4, 2)), f"{_num(d['low_sd'])} and {_num(d['high_sd'])} SD"), "envelope": ((0, (1, 1.5)), "mean power")}
        for key, name in CURVES.items():
            handles.append(Line2D([], [], color=CURVE_COLOUR[key], lw=1.2, marker=CURVE_MARK[key], ms=3.4, mec="white", mew=0.4, label=name))
            handles.append(Line2D([], [], color=CURVE_COLOUR[key], lw=0.8, ls=dash[key][0], label=dash[key][1]))
    for s in sets:
        span = any(e["end"] > e["start"] for c in clips for e in c.events if e["set"] == s)
        handles.append(Patch(color=ev_colour[s], alpha=0.3, lw=0, label=shown[s]) if span else Line2D([], [], color=ev_colour[s], lw=0.8, ls=(0, (3, 2)), label=shown[s]))
    if handles:
        fig.legend(handles=handles, loc="outside upper left", ncols=min((len(handles) + 1) // 2 if curves else len(handles), 4), frameon=False, handlelength=1.4)
    return fig


def _curves(axs, pick, step, rel, clips, line) -> None:
    """NSS and Hilbert envelope over their band-passed trace, both from its zero line up, with thresholds and crossings.
    The envelope shares the trace's scale. The NSS has one SD scale for the row, set so its highest point is 0.8 of
    the tallest trace, clear of the envelope; the threshold lines, named at the right, are its scale."""
    first = pick[0][0]["detect"]
    curves = lambda la: list(zip(CURVES, [tr for tr in la["traces"] if tr.kind == "curve"]))
    peak = {key: max(float(np.max(tr.y)) for p in pick for la in p for name, tr in curves(la) if name == key) for key in CURVES}
    gap, gain = step
    tall = peak["envelope"] * gain
    k = {"envelope": gain, "nss": 0.8 * (tall if len(pick[0]) == 1 else min(tall, 0.6 * gap)) / max(first["high_sd"] * 1.1, peak["nss"])}
    ms = min(3.4, max(2.0, 9.0 / len(clips)))      # narrow columns: crossings a few ms apart stay apart
    for ax, c, p in zip(axs, clips, pick):
        for ln in ax.lines[:len(p)]:
            ln.set_alpha(0.45)                     # the trace steps back behind what is drawn over it
        for i, la in enumerate(p):
            base, d = -i * gap, la["detect"]
            for y in (d["low_sd"] * k["nss"], d["high_sd"] * k["nss"]):
                ax.axhline(base + y, color=CURVE_COLOUR["nss"], lw=0.6, ls=(0, (4, 2)), zorder=2.5)
            ax.axhline(base + d["envelope_level"] * k["envelope"], color=CURVE_COLOUR["envelope"], lw=0.6, ls=(0, (1, 1.5)), zorder=2.5)
            for key, tr in curves(la):
                ax.plot(rel(c, tr.x), base + tr.y * k[key], color=CURVE_COLOUR[key], lw=max(1.6 * line, 0.8), zorder=3.5 if key == "nss" else 3, solid_joinstyle="round")
            for key, level, x in d["marks"]:
                ax.plot(rel(c, x), np.full(len(x), base + level * k[key]), ls="", marker=CURVE_MARK[key], ms=ms, mfc=CURVE_COLOUR[key], mec="white",
                        mew=0.3, zorder=4)
    ax, size = axs[-1], axs[-1].yaxis.label.get_size()
    lo, hi = ax.get_ylim()
    low, high = first["low_sd"], first["high_sd"]
    labels = [(low, f"{_num(low)} SD"), (high, f"{_num(high)} SD")]
    if (high - low) * k["nss"] / (hi - lo) * ax.get_position().height * ax.figure.get_figheight() * 72 < 1.15 * size:
        labels = [((low + high) / 2, f"{_num(low)}, {_num(high)} SD")]      # too close for two lines of text
    for level, text in labels:
        ax.annotate(text, (1.0, level * k["nss"]), xycoords=ax.get_yaxis_transform(), xytext=(3, 0), textcoords="offset points", ha="left", va="center",
                    color=MUTED, annotation_clip=False)


def _median(y) -> float:
    return float(np.median(y)) if len(y) else 0.0


def _coloured(la: dict, colours: list[str]) -> list[tuple]:
    """(x, y, colour, baseline) per line of a layer. They share the first line's baseline, so an envelope still
    touches the peaks of the signal it belongs to."""
    lines = [t for t in la["traces"] if t.kind == "line"]
    return [(t.x, t.y, colours[min(m, len(colours) - 1)], _median(lines[0].y)) for m, t in enumerate(lines)]


def _layer_title(la: dict) -> str:
    p = la["params"]
    lo, hi = next(((p.get(a), p.get(b)) for a, b in (("low_hz", "high_hz"), ("lfp_low", "lfp_high")) if a in p), (None, None))
    band = "" if lo is None and hi is None else f" {_num(lo)}–{_num(hi)} Hz" if lo and hi else f" >{_num(lo)} Hz" if lo else f" <{_num(hi)} Hz" if hi else ""
    return f"{la['channel'] + ' ' if la['channel'] else ''}{la['label']}{band}"


def _lanes(axs, clips, lanes, unit, rel, st, max_pts, line, bars, low_bar=False) -> tuple[float, float]:
    """One lane per channel, each on its median, a single scale over all lanes and clips. A channel in another unit
    than the first is scaled to its lane instead, and says so beside its name. One lane with an axis shows true values.
    ``low_bar`` keeps the scale bar below the first lane's zero line. Returns (distance between lanes, gain)."""
    p2p = [float(np.ptp(tr[0][1])) if len(tr[0][1]) else 0.0 for col in lanes for _, u, tr in col if u == lanes[0][0][1] and tr]
    n = len(lanes[0])
    step = (max(p2p) * 1.05 if n == 1 else 1.1 * float(np.median(p2p))) or 1.0
    axis = n == 1 and not bars
    gain = 1.0 if axis else float(st["gain"]) or 1.0
    own = {}
    for i, (_, u, _) in enumerate(lanes[0]):
        if u != lanes[0][0][1]:
            own[i] = max(float(np.ptp(col[i][2][0][1])) for col in lanes) or 1.0
    top, bottom = [], []
    for ax, c, col in zip(axs, clips, lanes):
        for i, (_, _, traces) in enumerate(col):
            for x, y, colr, base in traces:
                y = np.asarray(y, float) - (0.0 if axis else base)
                y = y * gain * (step / own[i] if i in own else 1.0)
                if y.size:
                    top.append(y.max() - i * step)
                    bottom.append(y.min() - i * step)
                px, py = decimate_minmax(np.asarray(x, float), y - i * step, max_pts)
                for gap in c.gaps:                          # dropped samples are a hole, not a straight line
                    j = np.searchsorted(px, gap[1])
                    px, py = np.insert(px, j, gap[1]), np.insert(py, j, np.nan)
                ax.plot(rel(c, px), py, lw=line, color=colr, solid_joinstyle="round")
    lo, hi = min(bottom, default=-1.0), max(top, default=1.0)
    names = [ch + (f" ({u}, own scale)" if i in own else "") for i, (ch, u, _) in enumerate(lanes[0])]
    for ci, ax in enumerate(axs):
        ax.set_ylim(lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
        if not axis:
            ax.spines["left"].set_visible(False)
            ax.set_yticks([-i * step for i in range(n)] if ci == 0 else [], names if ci == 0 else [])
            ax.tick_params(axis="y", length=0)
        elif ci == 0:
            ax.set_ylabel(f"{names[0]} ({_mu(unit)})" if unit else names[0])
    if not axis:                                       # stacked lanes have no axis, so they always get a bar
        bar = _nice((0.5 if n == 1 else 1.0) * step * 1.0 / gain)
        ax = axs[-1]
        trans = ax.get_yaxis_transform()
        y0 = lo if n > 1 or low_bar else (lo + hi - bar * gain) / 2
        ax.plot([1.02, 1.02], [y0, y0 + bar * gain], color=INK, lw=1.0, transform=trans, clip_on=False, solid_capstyle="butt")
        ax.annotate(f"{_num(bar)} {_mu(unit)}".strip(), (1.02, y0 + bar * gain / 2), xycoords=trans, xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", rotation=90, annotation_clip=False)
    return step, gain


def _image_row(fig, axs, clips, r, rel) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    trs = []
    for c in clips:
        la = [x for x in c.layers if x["key"] == r["key"]][r["i"]]
        trs.append((la, [t for t in la["traces"] if t.kind == "image"][0], [t for t in la["traces"] if t.kind == "line"]))
    vals = np.concatenate([np.asarray(t.z)[np.isfinite(t.z)].ravel() for _, t, _ in trs])
    div = trs[0][1].cmap == "diverging"
    if not vals.size:
        vmin, vmax = 0.0, 1.0
    elif div:
        vmax = float(np.percentile(np.abs(vals), 99)) or 1.0
        vmin = -vmax
    else:
        vmin, vmax = (float(v) for v in np.percentile(vals, [1, 99]))
    cmap = LinearSegmentedColormap.from_list("sink_source", ["#1c5cab", "#efefef", "#b3282d"]) if div else "viridis"
    unit, scale = trs[0][1].zlabel, 1.0
    if unit.startswith("µV") and max(abs(vmin), abs(vmax)) >= 1e4:      # no "1e6" floating over the colour bar
        unit, scale = "mV" + unit[2:], 1e-3
    im = None
    for ci, (ax, c, (la, tr, lines)) in enumerate(zip(axs, clips, trs)):
        f, z, x = np.asarray(tr.f, float), np.asarray(tr.z, float), np.asarray(tr.x, float)
        q = max(int(np.ceil(x.size / 1500)), 1)       # finer than print; block-mean keeps signed maps unbiased
        if q > 1:
            m = x.size // q * q
            b = z[:, :m].reshape(f.size, -1, q)
            z, x = (b.mean(axis=2) if div else b.max(axis=2)), x[:m].reshape(-1, q).mean(axis=1)
        if x.size > 1 and f.size > 1:
            im = ax.pcolormesh(rel(c, x), f, z * scale, cmap=cmap, vmin=vmin * scale, vmax=vmax * scale, shading="nearest", rasterized=True)
        for t in lines:
            ax.plot(rel(c, t.x), t.y, lw=0.4, color=INK)
        if tr.log_f:
            ax.set_yscale("log")
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        if ci == 0:
            ax.set_ylabel(la["ylabel"].replace("frequency (Hz)", "Hz").replace("height above tip", "height"))
    if im is not None:
        cb = fig.colorbar(im, ax=list(axs), aspect=12, pad=0.01, fraction=0.05)
        cb.set_label(unit)
        cb.outline.set_visible(False)



def render(clips: list[Clip], style: dict | None = None, fmt: str = "png", dpi: int = 300, labels: dict[str, str] | None = None) -> bytes:
    """The figure as file contents. SVG and PDF keep the text as text and the traces as paths, for Illustrator or Inkscape."""
    import matplotlib as mpl
    buf = _io.BytesIO()
    st = {**FIGURE, **(style or {})}
    with _RENDER, mpl.rc_context(_rc(st)):
        figure(clips, st, labels).savefig(buf, format=fmt, dpi=dpi, facecolor="white")
    return buf.getvalue()


def can_draw() -> bool:
    import importlib.util
    return importlib.util.find_spec("matplotlib") is not None


# ---------------------------------------------------------------------------
# Export and saved state
# ---------------------------------------------------------------------------

def clips_dir(ts: TimeSeries) -> Path:
    return _det.results_dir(ts, "clips")


def load(ts: TimeSeries) -> dict:
    """The recipe saved for this recording, or the defaults. When a saved recipe no longer fits (an analysis from a
    plugin that is not loaded), the chosen periods are kept and the rest falls back to the defaults."""
    try:
        saved = json.loads((clips_dir(ts) / "clips.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return normalise(ts, {})
    for keep in (saved, {k: saved[k] for k in ("clips", "marks") if k in saved}):
        try:
            return normalise(ts, keep)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return normalise(ts, {})


def save(ts: TimeSeries, recipe: dict) -> dict:
    r = normalise(ts, recipe)
    p = clips_dir(ts) / "clips.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


def _provenance(ts: TimeSeries, r: dict, clips: list[Clip], files: list[str]) -> dict:
    from importlib.metadata import PackageNotFoundError, version
    from .paths import relative
    try:
        ver = version("ephys-core")
    except PackageNotFoundError:
        ver = None
    ref = clips[0]
    return {"recipe": r, "recording": str(relative(ts.source)) if ts.source and ts.source != "synthetic" else ts.source, "stream": ts.stream,
            "fs_recorded": ts.fs, "fs_exported": ref.fs, "channels": ref.channels, "units": ref.units, "bad_channels": ref.bad, "bad_channels_left_out": ref.left_out,
            "layers": [{**{k: la[k] for k in ("key", "analysis", "label", "params", "channel")},
                        **({"detect": {k: v for k, v in la["detect"].items() if k != "marks"}} if la.get("detect") else {})} for la in ref.layers],
            "gaps": {c.file: c.gaps for c in clips if c.gaps}, "signal_chain": ts.recording_meta.get("signal_chain") or [],
            "files": files, "ephys_core": ver, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def export(ts: TimeSeries, recipe: dict, name: str = "clips", out_dir: str | Path | None = None,
           formats: Iterable[str] = ("npz", "csv", "svg", "png"), *, overwrite: bool = False, layout: dict | None = None,
           event_sets: dict[str, dict] | None = None, progress: Callable[[float, str], None] | None = None) -> dict:
    """Write the clips of ``recipe`` (or of an exported ``clips.json``) into ``out_dir / name``; ``out_dir`` defaults to
    ``<recording>/dataanalyzer/…/clips``. An existing export of that name is kept, and the new one numbered, unless
    ``overwrite``. Returns ``{dir, files, clips}``."""
    recipe = recipe.get("recipe", recipe)
    formats = list(dict.fromkeys(formats))
    wrong = set(formats) - set(DATA_FORMATS) - set(FIGURE_FORMATS)
    if wrong or not formats:
        raise ValueError(f"choose formats from {DATA_FORMATS + FIGURE_FORMATS}" + (f", not {sorted(wrong)}" if wrong else ""))
    figs = [f for f in formats if f in FIGURE_FORMATS]
    if figs and not can_draw():
        raise ValueError("figures need matplotlib: install ephys-core[plots], or export only the data")
    r = normalise(ts, recipe)
    if figs and sum(c["on"] for c in r["clips"]) > FIGURE_MAX_CLIPS:
        raise ValueError(f"a figure takes at most {FIGURE_MAX_CLIPS} clips side by side; select fewer, or export only the data")
    say = progress or (lambda f, m: None)
    clips = extract(ts, r, layout=layout, event_sets=event_sets, progress=lambda f, m: say(0.5 * f, m))
    images = {f: render(clips, r["figure"], f, labels=r["labels"]) for f in figs}      # before any file is written, so a failure leaves nothing behind
    base = Path(out_dir) if out_dir is not None else clips_dir(ts)
    folder, k = base / _slug(name), 2
    while folder.exists() and not overwrite:
        folder, k = base / f"{_slug(name)}_{k}", k + 1
    folder.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for f, body in images.items():
        files.append(folder / f"figure.{f}")
        files[-1].write_bytes(body)
    for i, c in enumerate(clips):
        say(0.6 + 0.4 * i / len(clips), f"writing {c.name}")
        for f in formats:
            if f in DATA_FORMATS:
                files += write_data(c, folder, f)
    names = [p.name for p in files]
    (folder / "clips.json").write_text(json.dumps(_provenance(ts, r, clips, names), indent=1, default=str), encoding="utf-8")
    return {"dir": str(folder), "files": names + ["clips.json"], "clips": len(clips)}
