"""How the event detectors compare: against hand labels, and against each other.

The input is what the detectors already save (``detect.run`` results, the TTL pulses of
``detect.online_detections``, or any event list wrapped with ``detect.make_result``) plus the CSV a review
page exports: one row per *candidate* with a ``label`` of ``yes`` / ``no`` / ``unsure`` (:func:`read_labels`).

**Matching.** A detection finds a candidate when the two overlap in time (``tol_ms`` widens the candidate). A
recorded online pulse counts at its rising edge only, the moment the detector fired, however long the pulse is.

**What is measured** (:func:`score`). The labels are a review of candidates that some detector proposed, not
every ripple in the recording, so a detection can fall where nobody ever looked:

* ``precision`` - detections that are real ripples: of the candidates labelled yes or no that the detector
  found, the share labelled yes.
* ``reviewed_share`` - how much of the detector's output that number speaks for: the share of its detections that
  fall on a labelled candidate (yes, no or unsure). ``precision_floor`` is the precision if every detection
  nobody reviewed were false.
* ``recall`` - ripples caught: of the candidates labelled yes, the share the detector found. Ripples no detector
  proposed for review are missing from it, so it flatters the detectors that proposed the candidates.
* ``latency`` - detection time minus the labelled ripple start, for detectors that have a detection time: the
  recorded online pulses (``latency_kind`` "recorded") and events carrying ``detected``, the time a causal
  algorithm would have fired (``"simulated"``). An offline detector looks both ways in time and places its
  start afterwards, so it has no latency. Candidates without a measured start are left out.

**Different thresholds.** Detectors tuned to fire at different rates are not comparable by precision and recall
alone: firing more always catches more. :func:`curve` raises each detector's threshold on its saved event
``score``, and ``at_rate`` reads every curve at one common rate of detections per minute (by default the
lowest rate among them that is at least one per minute). A threshold can only be raised this way, so a run made with a low threshold says more.

**Labelling a sample of what nobody reviewed.** :func:`sample_unreviewed` draws a random sample of the detections
that fall on no labelled candidate, in groups (strata) by which detector made them. Once labelled, each sampled
event stands for its share of the group: a ``weight`` of group size / number labelled (:func:`read_labels` with the
sample's CSV as ``extents``), against 1 for a candidate reviewed outright. Precision, recall and the curves use the
weights, so they estimate what labelling every one of those detections would give; ``tp`` / ``fp`` / ``fn`` stay the
events actually labelled, and the intervals use the effective number of events. ``represented_share`` is the share
of a detector's output the labels speak for with those weights. :func:`labels_csv` writes several rounds as one file.

:func:`benchmark` puts it together for one recording and :func:`pool` joins several recordings into one, on
the same algorithms in every one of them.
"""

from __future__ import annotations

import csv
import io as _io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

YES, NO, UNSURE = "yes", "no", "unsure"
LABELS_FILE = "labels.csv"
CURVE_POINTS = 60
MIN_RATE = 1.0          # detections per minute: below this a run is not used as the common rate, unless all are


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

@dataclass
class Labels:
    """Hand-reviewed candidates, sorted by start. ``label`` "" = in the file but not labelled yet."""
    start: np.ndarray
    end: np.ndarray
    peak: np.ndarray
    label: np.ndarray
    onset: np.ndarray                       # measured ripple start that latencies count from; NaN when unknown
    source: str = ""
    recording: np.ndarray = field(default_factory=lambda: np.zeros(0, int))     # index of the recording, when pooled
    weight: np.ndarray = field(default_factory=lambda: np.zeros(0))             # events each one stands for (1 = itself)

    def __post_init__(self) -> None:
        if self.recording.size != self.start.size:
            self.recording = np.zeros(self.start.size, int)
        if self.weight.size != self.start.size:
            self.weight = np.ones(self.start.size)

    def __len__(self) -> int:
        return int(self.start.size)

    def counts(self) -> dict[str, int]:
        return {k: int(np.sum(self.label == k)) for k in (YES, NO, UNSURE)} | {"unlabelled": int(np.sum(self.label == ""))}

    def take(self, m: np.ndarray) -> "Labels":
        return Labels(self.start[m], self.end[m], self.peak[m], self.label[m], self.onset[m], self.source, self.recording[m], self.weight[m])


def _num(row: dict, key: str) -> float:
    try:
        v = float(row.get(key) or "nan")
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _rows(source: str | Path | _io.TextIOBase) -> tuple[list[dict], list[str]]:
    text = source.read() if hasattr(source, "read") else Path(source).read_text(encoding="utf-8-sig")
    r = csv.DictReader(ln for ln in text.lstrip("\ufeff").splitlines() if ln.strip() and not ln.startswith("#"))
    return list(r), list(r.fieldnames or [])


def read_labels(source: str | Path | _io.TextIOBase, extents: str | Path | None = None, half_ms: float = 25.0) -> Labels:
    """A review page's CSV. A candidate's window is ``start``-``end``; rows that have none (candidates only the
    online detector proposed) get ``half_ms`` either side of ``t``. Latencies count from ``hb_start`` (where the
    ripple band's Hilbert power crosses its session mean, measured the same way for every candidate) or, when
    the file has no such value for a row, from ``start``. ``extents``: a CSV with the same ``id`` column to take
    missing ``start``, ``end`` and ``hb_start`` values from; when it is the CSV of :func:`sample_unreviewed`
    (columns ``stratum`` and ``stratum_size``) each labelled event gets the weight stratum size / labelled in that
    stratum, so a half-finished page counts for what is labelled. A ``weight`` column in the label file itself is
    used as it is. Several raters in one file: the majority, a tie is ``unsure``."""
    rows, cols = _rows(source)
    if "label" not in cols:
        raise ValueError("not a label export: there is no 'label' column" + (f" (found {', '.join(cols[:8])})" if cols else " (the file is empty)"))
    if not {"t", "start", "peak", "peak_t"} & set(cols):
        raise ValueError("the label file has no time column (t, peak, peak_t or start)")
    ext = {r.get("id"): r for r in _rows(extents)[0]} if extents else {}
    by_id: dict[str, dict] = {}
    votes: dict[str, list[str]] = {}
    for k, r in enumerate(rows):
        key = (r.get("id") or "").strip() or f"t{r.get('t') or r.get('peak') or r.get('start') or k}"
        by_id.setdefault(key, r)
        lab = (r.get("label") or "").strip().lower()
        if lab and lab not in (YES, NO, UNSURE):
            raise ValueError(f"unknown label {lab!r}: expected yes, no or unsure")
        votes.setdefault(key, []).extend([lab] if lab else [])
    S, E, P, L, O, W = [], [], [], [], [], []
    done: dict[str, int] = {}
    for key, v in votes.items():
        if v and ext.get(key, {}).get("stratum"):
            done[ext[key]["stratum"]] = done.get(ext[key]["stratum"], 0) + 1
    for key, r in by_id.items():
        x = ext.get(key, {})
        r = {**r, **{c: x[c] for c in ("start", "end") if math.isnan(_num(r, c)) and x.get(c)}}
        a, b = _num(r, "start"), _num(r, "end")
        p = next((v for v in (_num(r, c) for c in ("t", "peak", "peak_t", "hb_peak")) if not math.isnan(v)), math.nan)
        hb = _num(r, "hb_start")
        if math.isnan(hb) and key in ext:
            hb = _num(ext[key], "hb_start")
        onset = a if math.isnan(hb) else hb
        if math.isnan(a) or math.isnan(b):
            if math.isnan(p):
                continue
            a, b = p - half_ms / 1e3, p + half_ms / 1e3
        v = votes[key]
        top = sorted(((v.count(x), x) for x in set(v)), reverse=True)
        lab = "" if not v else UNSURE if len(top) > 1 and top[0][0] == top[1][0] else top[0][1]
        w, size = _num(r, "weight"), _num(x, "stratum_size")
        if math.isnan(w):
            w = size / done[x["stratum"]] if votes[key] and x.get("stratum") and not math.isnan(size) else 1.0
        W.append(w)
        S.append(a); E.append(max(a, b)); P.append((a + b) / 2 if math.isnan(p) else p); L.append(lab); O.append(onset)
    o = np.argsort(np.array(S, float), kind="stable")
    arr = lambda v, t=float: np.array(v, dtype=t)[o]
    return Labels(arr(S), arr(E), arr(P), arr(L, "U8"), arr(O), "" if hasattr(source, "read") else Path(source).name, weight=arr(W))


def labels_csv(*parts: Labels) -> str:
    """Several rounds of labels on one recording as one label file, weights included. Unlabelled events are left out."""
    buf = _io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "t", "start", "end", "hb_start", "label", "weight", "source"])
    for k, lab in enumerate(parts, 1):
        for i in np.flatnonzero(lab.label != ""):
            w.writerow([f"r{k}-{i}", *(f"{v:.6f}" for v in (lab.peak[i], lab.start[i], lab.end[i])),
                        "" if math.isnan(lab.onset[i]) else f"{lab.onset[i]:.6f}", lab.label[i], f"{lab.weight[i]:.6g}", lab.source])
    return buf.getvalue()


def sample_unreviewed(results: dict[str, dict], labels: Labels, per_stratum: int = 20, seed: int = 0) -> list[dict[str, Any]]:
    """A random sample of the detections nobody reviewed, to label next. Detections of ``results`` that fall on no
    labelled candidate and overlap each other are one event; an event belongs to the stratum of the *first*
    algorithm in ``results`` that made it, so put the one with the fewest detections first. Up to ``per_stratum``
    events are drawn from each, in random order (so labelling only the first part of the list is still a random
    sample). Each is ``{"id", "start", "end", "stratum", "stratum_size", "by"}``. Keep ``stratum`` and ``by`` off a
    review page: they say which detector found the event."""
    lab = labels.take(labels.label != "")
    ev = []
    for name, r in results.items():
        w = _windows(r)
        ev += [(a, b, name) for a, b in w[~_hits(w[:, 0], w[:, 1], lab.start, lab.end), :2]]
    groups: list[list] = []
    for a, b, name in sorted(ev):
        if groups and a <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], b)
            groups[-1][2].add(name)
        else:
            groups.append([a, b, {name}])
    rng, out = np.random.default_rng(seed), []
    for name in results:
        mine = [g for g in groups if next(n for n in results if n in g[2]) == name]
        for i in rng.choice(len(mine), min(per_stratum, len(mine)), replace=False):
            a, b, by = mine[i]
            out.append({"start": float(a), "end": float(b), "stratum": name, "stratum_size": len(mine),
                        "by": [n for n in results if n in by]})
    return [{"id": k, **out[i]} for k, i in enumerate(rng.permutation(len(out)))]


def labels_path(ts) -> Path:
    from .detect import results_dir
    return results_dir(ts, "labels") / LABELS_FILE


def _with_name(path: Path) -> Labels | None:
    if not path.is_file():
        return None
    lab = read_labels(path)
    first = path.read_text(encoding="utf-8-sig").splitlines()[:1]
    m = re.match(r"# labels: (.+)", first[0]) if first else None
    lab.source = m.group(1).strip() if m else path.name
    return lab


def folder_labels(folder: Path) -> Labels | None:
    """The labels in one results folder (``…/dataanalyzer/<stream>``), without opening the recording."""
    return _with_name(Path(folder) / "labels" / LABELS_FILE)


def load_labels(ts) -> Labels | None:
    """The labels saved with this recording by :func:`save_labels`, or None."""
    return _with_name(labels_path(ts))


def save_labels(ts, text: str, name: str = "") -> Labels:
    """Keep a copy of a review page's CSV with the recording (``dataanalyzer/…/labels/labels.csv``). Refused when
    it is not a label file or when its events are not inside this recording."""
    lab = read_labels(_io.StringIO(text))
    if not len(lab):
        raise ValueError("no labelled events in the file")
    inside = (lab.peak >= ts.t[0]) & (lab.peak <= ts.t[-1])
    if inside.mean() < 0.9:
        raise ValueError(f"only {int(inside.sum())} of {len(lab)} labelled events fall inside this recording "
                         f"({ts.t[0]:.0f}–{ts.t[-1]:.0f} s): these labels belong to another one")
    p = labels_path(ts)
    p.parent.mkdir(parents=True, exist_ok=True)
    name = " ".join((name or "labels").split())
    p.write_text(f"# labels: {name}\n" + text.lstrip("\ufeff"), encoding="utf-8")
    lab.source = name
    return lab


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _is_online(result: dict) -> bool:
    return bool(result.get("online"))


def _windows(result: dict) -> np.ndarray:
    """(n, 4): start, end, score, detection time of every accepted event, by start."""
    online = _is_online(result)
    out = []
    for e in result["events"]:
        a = float(e["start"])
        d = a if online else e.get("detected")
        s = e.get("score")
        out.append((a, a if online else max(a, float(e["end"])), math.nan if s is None else float(s), math.nan if d is None else float(d)))
    w = np.array(out, float).reshape(-1, 4)
    return w[np.argsort(w[:, 0], kind="stable")]


def _hits(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """For each window [a0, a1], whether any window [b0, b1] (sorted by b0) overlaps it."""
    if not len(b0):
        return np.zeros(len(a0), bool)
    ends = np.maximum.accumulate(b1)
    j = np.searchsorted(b0, a1, "right") - 1
    return (j >= 0) & (ends[np.maximum(j, 0)] >= a0)


def wilson(k: float, n: float, z: float = 1.96) -> list[float] | None:
    """95 % interval of a proportion."""
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def _share(w: np.ndarray, k: np.ndarray, n: np.ndarray) -> tuple[float | None, list[float] | None]:
    """Weighted share of the events ``n`` that are ``k``, with its interval at the effective number of events."""
    s = float(w[n].sum())
    if not s:
        return None, None
    p, n_eff = float(w[k & n].sum()) / s, s * s / float((w[n] ** 2).sum())
    return p, wilson(p * n_eff, n_eff)


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _f1(p: float | None, r: float | None) -> float | None:
    return None if p is None or r is None else 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _latency(v: np.ndarray, of: int) -> dict | None:
    """``of``: candidates found; ``n``: those with a measured start and a detection time."""
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return {"n": int(v.size), "of": int(of), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def found(result: dict, labels: Labels, tol_ms: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per labelled candidate: found or not, the best score among the detections on it, and the time of the first
    detection on it (NaN when the detector has no detection time)."""
    w, tol = _windows(result), tol_ms / 1e3
    lo, hi = labels.start - tol, labels.end + tol
    hit = _hits(lo, hi, w[:, 0], w[:, 1])
    best, when = np.full(len(labels), math.nan), np.full(len(labels), math.nan)
    for i in np.flatnonzero(hit):
        m = w[(w[:, 0] <= hi[i]) & (w[:, 1] >= lo[i])]
        if np.isfinite(m[:, 2]).any():
            best[i] = np.nanmax(m[:, 2])
        if np.isfinite(m[:, 3]).any():
            when[i] = np.nanmin(m[:, 3])
    return hit, best, when


def score(result: dict, labels: Labels, duration_s: float, tol_ms: float = 0.0) -> dict[str, Any]:
    """One detector against the labels; see the module docstring for what each number means."""
    w, tol = _windows(result), tol_ms / 1e3
    hit, _, when = found(result, labels, tol_ms)
    yes, no = labels.label == YES, labels.label == NO
    tp, fp, fn = int((hit & yes).sum()), int((hit & no).sum()), int((~hit & yes).sum())
    on = lambda m: _hits(w[:, 0], w[:, 1], labels.start[m] - tol, labels.end[m] + tol)
    reviewed, confirmed = int(on(labels.label != "").sum()), int(on(yes).sum())
    W, n = labels.weight, len(w)
    (p, p_ci), (r, r_ci) = _share(W, yes, hit & (yes | no)), _share(W, hit, yes)
    # detections the labels stand for: those on a candidate reviewed outright, plus each sampled one times its weight
    lab = labels.label != ""
    outright = on(lab & (W == 1))
    rep = float(outright.sum()) + sum(float(x) * int((on(lab & (W == x)) & ~outright).sum()) for x in np.unique(W[lab & (W != 1)]))
    rep = min(float(n), rep)
    wp, wn = float(W[hit & yes].sum()), float(W[hit & no].sum())
    lat = 1e3 * (when - labels.onset)
    seen = hit & (labels.label != "")
    kind = "recorded" if _is_online(result) else "simulated" if np.isfinite(w[:, 3]).any() else None
    return {"n_events": n, "per_min": _ratio(60.0 * n, duration_s),
            "tp": tp, "fp": fp, "fn": fn, "on_unsure": int((hit & (labels.label == UNSURE)).sum()),
            "precision": p, "precision_ci": p_ci, "recall": r, "recall_ci": r_ci, "f1": _f1(p, r),
            "n_reviewed": reviewed, "n_confirmed": confirmed, "n_unreviewed": n - reviewed,
            "reviewed_share": _ratio(reviewed, n), "confirmed_share": _ratio(confirmed, n),
            "represented_share": _ratio(rep, n),
            "precision_floor": _ratio(wp, wp + wn + n - rep),
            "latency_kind": kind,
            "latency_confirmed": _latency(lat[hit & yes], tp) if kind else None,
            "latency_detected": _latency(lat[seen], int(seen.sum())) if kind else None}


# ---------------------------------------------------------------------------
# Same rate, and agreement
# ---------------------------------------------------------------------------

def curve(result: dict, labels: Labels, duration_s: float, tol_ms: float = 0.0, points: int = CURVE_POINTS) -> list[dict] | None:
    """Precision and recall while the threshold on the saved ``score`` is raised, from the run as it is (first
    point) up. None when the events carry no usable score (a TTL pulse without the detector's feature)."""
    s = _windows(result)[:, 2]
    if s.size < 2 or not np.isfinite(s).all() or np.ptp(s) == 0:
        return None
    _, best, _ = found(result, labels, tol_ms)
    yes, no = labels.label == YES, labels.label == NO
    ordered = np.sort(s)
    out = []
    for thr in np.unique(ordered[np.unique(np.linspace(0, s.size - 1, points).astype(int))]):
        out.append(_point(ordered, best, yes, no, thr, duration_s, labels.weight))
    return out


def _point(ordered, best, yes, no, thr, duration_s, w) -> dict:
    n = int(ordered.size - np.searchsorted(ordered, thr, "left"))
    h = np.nan_to_num(best, nan=-np.inf) >= thr
    tp, fp = int((h & yes).sum()), int((h & no).sum())
    (p, _), (r, _) = _share(w, yes, h & (yes | no)), _share(w, h, yes)
    return {"threshold": float(thr), "n_events": n, "per_min": _ratio(60.0 * n, duration_s),
            "tp": tp, "fp": fp, "precision": p, "recall": r, "f1": _f1(p, r)}


def at_rate(result: dict, labels: Labels, duration_s: float, per_min: float, tol_ms: float = 0.0) -> dict | None:
    """The point of :func:`curve` where the detector keeps its ``per_min`` highest-scoring detections per minute.
    None when it never fired that often or has no score to threshold."""
    s = np.sort(_windows(result)[:, 2])
    k = int(round(per_min * duration_s / 60.0))
    if s.size < 2 or not np.isfinite(s).all() or np.ptp(s) == 0 or k < 1 or k > s.size:
        return None
    _, best, _ = found(result, labels, tol_ms)
    return _point(s, best, labels.label == YES, labels.label == NO, s[s.size - k], duration_s, labels.weight)


def agreement(results: dict[str, dict], tol_ms: float = 0.0) -> list[list[float | None]]:
    """``m[i][j]``: the share of detector i's detections that detector j also made (so row i, column j and row
    j, column i differ when one fires more than the other)."""
    W, tol = [_windows(r) for r in results.values()], tol_ms / 1e3
    return [[_ratio(int(_hits(a[:, 0] - tol, a[:, 1] + tol, b[:, 0], b[:, 1]).sum()), len(a)) for b in W] for a in W]


# ---------------------------------------------------------------------------
# Everything at once
# ---------------------------------------------------------------------------

def _inside(sections, a, b) -> np.ndarray:
    return np.any([(a >= s) & (b <= e) for s, e in sections], axis=0) if sections else np.ones(len(a), bool)


def benchmark(results: dict[str, dict], labels: Labels | None, duration_s: float, tol_ms: float = 0.0,
              rate: float | None = None, sections: list | None = None) -> dict[str, Any]:
    """Compare ``results`` (name -> saved result). Without labels only the counts and the agreement are filled.
    ``rate``: detections per minute at which every algorithm is also read (default: the lowest rate among those
    with a score, runs under ``MIN_RATE`` aside). ``sections``: count only what lies inside these stretches [[t0, t1], ...]."""
    if sections:
        cut = lambda r: {**r, "events": [e for e in r["events"] if any(a <= e["start"] and e["end"] <= b for a, b in sections)]}
        results = {k: cut(r) for k, r in results.items()}
        labels = labels.take(_inside(sections, labels.start, labels.end)) if labels is not None else None
        duration_s = float(sum(b - a for a, b in sections))
    rows, hits, curves = [], {}, {}
    for name, r in results.items():
        row = {"name": name, "label": r.get("label", name), "channel": r.get("channel"), "online": _is_online(r)}
        if labels is not None:
            row.update(score(r, labels, duration_s, tol_ms))
            hits[name] = found(r, labels, tol_ms)[0]
            curves[name] = curve(r, labels, duration_s, tol_ms)
        else:
            row.update(n_events=len(r["events"]), per_min=_ratio(60.0 * len(r["events"]), duration_s))
        rows.append(row)
    out = {"rows": rows, "names": list(results), "agreement": agreement(results, tol_ms), "duration_s": duration_s,
           "tol_ms": tol_ms, "curves": curves, "labels": None, "candidates": [], "rate": None}
    if labels is None:
        return out
    if rate is None:
        rates = [row["per_min"] for row in rows if curves[row["name"]] and row["per_min"]]
        # a run that hardly fired would drag everyone down to a handful of detections
        rate = min([x for x in rates if x >= MIN_RATE] or rates, default=None)
    if rate:
        for row in rows:
            row["at_rate"] = at_rate(results[row["name"]], labels, duration_s, rate, tol_ms)
    out["rate"] = rate
    out["labels"] = {"source": labels.source, **labels.counts(), "sampled": int(((labels.weight != 1) & (labels.label != "")).sum())}
    out["candidates"] = [{"start": float(labels.start[i]), "end": float(labels.end[i]), "peak": float(labels.peak[i]),
                          "label": str(labels.label[i]), "recording": int(labels.recording[i]),
                          "by": [n for n in hits if hits[n][i]]} for i in range(len(labels)) if labels.label[i]]
    return out


def pool(recordings: list[dict[str, Any]], names: Iterable[str] | None = None, **kw) -> dict[str, Any]:
    """Several recordings as one. Each is ``{"key", "results", "labels", "t0", "t1"}`` (optionally ``sections``).
    A recording without labels, or missing one of the algorithms, is left out and listed in ``skipped``: every
    algorithm is scored on exactly the same recordings. ``names`` defaults to every algorithm found anywhere."""
    names = list(names) if names is not None else list(dict.fromkeys(n for r in recordings for n in r["results"]))
    used, skipped, merged, parts, offset = [], [], {}, [], 0.0
    for rec in recordings:
        missing = [n for n in names if n not in rec["results"]]
        if rec.get("labels") is None or missing:
            skipped.append({"key": rec["key"], "why": "no hand labels" if rec.get("labels") is None else "no run of " + ", ".join(missing)})
            continue
        lab, sec = rec["labels"], rec.get("sections")
        keep = lambda e: not sec or any(a <= e["start"] and e["end"] <= b for a, b in sec)
        if sec:
            lab = lab.take(_inside(sec, lab.start, lab.end))
        dt = offset - rec["t0"]
        for n in names:
            r = rec["results"][n]
            m = merged.setdefault(n, {**r, "events": [], "channel": None, "_ch": [], "_params": []})
            m["_ch"].append(r.get("channel")); m["_params"].append(r.get("params"))
            for e in r["events"]:
                if keep(e):
                    m["events"].append({**e, "start": e["start"] + dt, "end": e["end"] + dt,
                                        **({"detected": e["detected"] + dt} if e.get("detected") is not None else {})})
        parts.append((lab, dt, len(used), rec))
        used.append(rec["key"])
        offset += rec["t1"] - rec["t0"] + 1.0                   # 1 s apart, so nothing overlaps across recordings
    if not used:
        return {"rows": [], "names": names, "recordings": [], "skipped": skipped, "candidates": [], "labels": None, "curves": {}, "agreement": [], "rate": None}
    cat = lambda f: np.concatenate([f(lab, dt, i) for lab, dt, i, _ in parts])
    labels = Labels(cat(lambda l, d, i: l.start + d), cat(lambda l, d, i: l.end + d), cat(lambda l, d, i: l.peak + d),
                    cat(lambda l, d, i: l.label), cat(lambda l, d, i: l.onset + d), f"{len(used)} recordings",
                    cat(lambda l, d, i: np.full(len(l), i)), cat(lambda l, d, i: l.weight))
    dur = sum(sum(b - a for a, b in rec["sections"]) if rec.get("sections") else rec["t1"] - rec["t0"] for *_, rec in parts)
    out = benchmark(merged, labels, float(dur), **kw)
    for row in out["rows"]:
        m = merged[row["name"]]
        ch = list(dict.fromkeys(c for c in m["_ch"] if c))
        row["channel"] = ", ".join(ch)
        row["mixed_params"] = any(p != m["_params"][0] for p in m["_params"])
    for c in out["candidates"]:                                 # back on each recording's own clock
        dt = parts[c["recording"]][1]
        for k in ("start", "end", "peak"):
            c[k] -= dt
    out.update(recordings=used, skipped=skipped)
    return out


def table(out: dict[str, Any]) -> list[dict[str, Any]]:
    """The comparison as flat rows for a CSV, ``Report.table`` or a DataFrame."""
    rows = []
    for r in out["rows"]:
        a, lc, ld = r.get("at_rate") or {}, r.get("latency_confirmed") or {}, r.get("latency_detected") or {}
        rows.append({"algorithm": r["label"], "name": r["name"], "channel": r["channel"], "detections": r["n_events"], "per_min": r["per_min"],
                     **{k: r.get(k) for k in ("reviewed_share", "represented_share", "precision", "precision_floor", "recall", "f1", "tp", "fp", "fn")},
                     "latency_confirmed_ms_mean": lc.get("mean"), "latency_confirmed_ms_sd": lc.get("sd"), "latency_confirmed_ms_median": lc.get("median"),
                     "latency_confirmed_n": lc.get("n"), "latency_detected_ms_mean": ld.get("mean"), "latency_detected_n": ld.get("n"),
                     "latency_kind": r.get("latency_kind"), "rate_per_min": out.get("rate") if a else None,
                     "precision_at_rate": a.get("precision"), "recall_at_rate": a.get("recall")})
    return rows


def to_csv(out: dict[str, Any]) -> str:
    rows, buf = table(out), _io.StringIO()
    if rows:
        w = csv.DictWriter(buf, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    return buf.getvalue()
