"""Screen every channel of a recording for sharp-wave ripples, with no probe map.

For electrodes whose layout is unknown (custom arrays, wire bundles, a probe whose map has not been
written down yet) nothing is assumed about which contact sits where. Every channel is screened on
its own with the standard single-channel ripple detector (the normalised squared signal of
:func:`ephys_core.swr.nss_events`: band-pass, square, smooth, normalise, 5 SD peak, 2 SD edges,
15–100 ms), and the events are then checked with evidence that a single channel can give:

* **rate** — kept events per minute of recording.
* **peak frequency** — zero crossings of the event in a *wider* band (``freq_band``, 80–300 Hz),
  so the estimate is not forced into the detection band. Ripples sit around 140–200 Hz.
* **duration** — between the 2 SD crossings.
* **sharp wave** — the 2–40 Hz LFP of the *same* channel, robust z over the session, at its
  largest deflection within ±``sw_win_ms`` of the ripple peak. The same measure at random times
  gives the chance level, and a binomial test says whether events carry a sharp wave more often
  than chance. The sign of a sharp wave depends on where the contact is (positive above
  radiatum, negative in it), so ``sw_polarity`` reports the majority sign and how consistent it is;
  a real ripple channel has one polarity.
* **individual events, not averages** — every event keeps a ±``example_ms`` snippet of the wideband,
  ripple-band and 2–40 Hz signals, and :func:`write_browser` writes ``browse.html``, a self-contained
  page to step through them channel by channel (kept and rejected, with every measure).
  ``sw_uV`` is the median per-event sharp-wave deflection in µV.
* **narrow band** — how much more the ripple band rises during the event than 300–450 Hz does
  (``narrow``). Muscle and connector noise are broadband (≈1); a ripple is not, even with the
  spikes riding on it.
* **shared** — the fraction of the other screened channels with an event at the same time. Kept as
  a measure; ripples can be shared by neighbouring contacts, so it is a veto only if asked for.

Vetoes, each optional and each leaving the event in ``rejected`` with its reason:
``duration`` (always), ``broadband`` (``narrow_min``; 0 = off), ``line_noise`` (``line_max``; a burst
of mains hum), ``reference`` (only when a ``noise_channel`` is named: its NSS is high too),
``movement`` (only when the recording has accelerometer / aux channels, or ``aux`` names them) and
``global`` (only when ``global_frac`` is set).

Each channel gets a **verdict** — ``likely`` / ``possible`` / ``unlikely`` / ``no events`` (rules in
:func:`verdict`) — and the channels are ranked by it and by the rate of events carrying a sharp
wave above chance. Thresholds are SDs of a squared signal, so plain noise yields a few events per
session on every channel: the sharp-wave test against chance, not the count, is what separates a
ripple channel from a noisy one.

    from ephys_core import io, swr_screen
    ts = io.load(paths.data("U3/2026-12-09_13-39-06"))
    res = swr_screen.screen(ts)                       # all electrode channels
    print(swr_screen.format_table(res))
    swr_screen.write_report(res, out_dir)             # index.html with ranked table + figures

``ephys-swr-screen PATH`` does the same from the command line, for one recording or every
recording under a folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

import numpy as np

from .analysis import bandpass, moving_average, remove_line
from .detect import motion_z
from .io import TimeSeries
from .swr import decimated, line_fraction, nss_events

VERDICTS = ("likely", "possible", "unlikely", "no events")


@dataclass
class ScreenParams:
    # detection: the standard normalised-squared-signal method
    low_hz: float = 120.0
    high_hz: float = 200.0
    order: int = 3
    smooth_ms: float = 8.8
    high_sd: float = 5.0
    low_sd: float = 2.0
    min_ms: float = 15.0
    max_ms: float = 100.0
    merge_ms: float = 30.0
    rate_hz: float = 1250.0
    line_hz: float = 60.0                  # notch mains harmonics inside the band first; 0 = off (50 in Europe)
    # evidence
    freq_band: tuple[float, float] = (80.0, 300.0)
    sw_band: tuple[float, float] = (2.0, 40.0)
    sw_win_ms: float = 50.0
    sw_z: float = 3.0
    n_chance: int = 2000
    hf_band: tuple[float, float] = (300.0, 450.0)
    # vetoes (all optional)
    narrow_min: float = 3.0                # broadband veto: band rise / high-frequency rise below this; 0 = off
    line_max: float = 0.5                  # line-noise veto: share of excess power at a mains harmonic; 1 = off
    noise_channel: str | None = None       # a contact that should not see ripples; None = no reference veto
    noise_sd: float = 3.0
    aux: str | list[str] | None = "auto"   # "auto" = the recording's aux channels if any; None = no movement veto
    move_z: float = 2.0
    global_frac: float | None = None       # reject when at least this share of other channels co-detect; None = off
    coincide_ms: float = 10.0
    # verdict
    min_events: int = 10
    p_likely: float = 0.01
    p_possible: float = 0.05
    polarity_min: float = 0.7
    freq_range: tuple[float, float] = (120.0, 250.0)
    sw_max_uV: float = 2000.0              # a mean "sharp wave" larger than this is an artefact; 0 = no ceiling
    shared_max: float = 0.8                # events on nearly every channel at once are common-mode; 1 = off
    # output
    batch: int = 8                         # channels decimated per pass over the file
    n_examples: int = 6                    # largest events drawn in each channel's report figure
    example_ms: float = 250.0              # half-width of the snippet kept for every event
    max_browse: int = 400                  # kept events per channel in browse.html (largest first if more)
    max_browse_rejected: int = 150
    seed: int = 0


@dataclass
class ChannelScreen:
    name: str
    index: int                              # recorded position, 0-based
    events: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    snippets: dict = field(default_factory=dict, repr=False)   # peak time -> (wideband, ripple, 2-40 Hz), float32


@dataclass
class ScreenResult:
    source: str
    stream: str
    duration_s: float
    fs: float
    params: dict
    channels: list[ChannelScreen]
    vetoes: dict                             # which optional vetoes actually ran
    notes: list[str] = field(default_factory=list)

    def ranked(self) -> list[ChannelScreen]:
        return sorted(self.channels, key=rank_key)

    def table(self) -> list[dict]:
        return [{"rank": i + 1, "channel": c.name, **c.summary} for i, c in enumerate(self.ranked())]

    def to_dict(self) -> dict:
        return {"source": self.source, "stream": self.stream, "duration_s": self.duration_s, "fs": self.fs,
                "params": self.params, "vetoes": self.vetoes, "notes": self.notes, "table": self.table(),
                "channels": [{f.name: getattr(c, f.name) for f in fields(c) if f.name != "snippets"}
                             for c in self.channels]}


# ---------------------------------------------------------------------------
# per-channel signals and measures
# ---------------------------------------------------------------------------

def _robust_z(x: np.ndarray) -> np.ndarray:
    c = float(np.median(x))
    s = float(1.4826 * np.median(np.abs(x - c))) or float(np.std(x)) or 1.0
    return (x - c) / s


def nss_row(x: np.ndarray, fs: float, p: ScreenParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(band-passed, smoothed squared, NSS) of one decimated channel."""
    xr = remove_line(x, fs, p.line_hz, p.low_hz, p.high_hz) if p.line_hz else x
    filt = bandpass(xr, fs, p.low_hz, p.high_hz, order=int(p.order))
    sq = filt ** 2
    win = int(round(p.smooth_ms / 1000.0 * fs))
    if win > 1:
        sq = moving_average(sq, win)
    sd = float(sq.std()) or 1.0
    return filt, sq, (sq - float(sq.mean())) / sd


def _power(x: np.ndarray, fs: float, band: tuple[float, float], p: ScreenParams) -> np.ndarray | None:
    if band[0] >= fs / 2.5:                 # above what the decimation kept
        return None
    hi = min(band[1], fs / 2.5)
    y = remove_line(x, fs, p.line_hz, band[0], hi) if p.line_hz else x
    y = bandpass(y, fs, band[0], hi, order=3) ** 2
    win = int(round(p.smooth_ms / 1000.0 * fs))
    return moving_average(y, win) if win > 1 else y


def event_frequency(wide: np.ndarray, t: np.ndarray, a: int, b: int, k: int, fs: float) -> float:
    """Frequency from zero crossings of the wide-band signal over the event (at least ±15 ms around the peak)."""
    h = int(round(0.015 * fs))
    lo, hi = max(min(a, k - h), 0), min(max(b, k + h + 1), wide.size)
    s = np.signbit(wide[lo:hi])
    zc = np.flatnonzero(s[1:] != s[:-1])
    if zc.size < 3:
        return float("nan")
    return float((zc.size - 1) / (2.0 * (t[lo + zc[-1]] - t[lo + zc[0]])))


def _sw_at(lfpz: np.ndarray, k: np.ndarray, h: int) -> np.ndarray:
    """Signed z of the largest |deflection| within ±h samples of each index in k."""
    out = np.empty(k.size)
    for i, c in enumerate(k):
        seg = lfpz[max(c - h, 0):c + h + 1]
        out[i] = seg[int(np.argmax(np.abs(seg)))] if seg.size else np.nan
    return out


def _chance_points(n: int, cand: list[dict], t: np.ndarray, rng: np.random.Generator, guard_s: float = 0.2) -> np.ndarray:
    if not t.size:
        return np.zeros(0, int)
    k = rng.integers(0, t.size, size=n * 2)
    if cand:
        s = np.array([e["start"] for e in cand]) - guard_s
        e = np.array([e["end"] for e in cand]) + guard_s
        tk = t[k]
        j = np.searchsorted(s, tk, "right") - 1
        inside = (j >= 0) & (tk <= e[np.clip(j, 0, None)])
        k = k[~inside]
    return k[:n]


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    if n <= 0 or k <= 0:
        return 1.0
    try:
        from scipy.stats import binom
        return float(binom.sf(k - 1, n, p))
    except ImportError:                      # pragma: no cover - scipy is a dependency
        return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def _channel_events(name: str, x: np.ndarray, t: np.ndarray, fs: float, p: ScreenParams,
                    rng: np.random.Generator) -> tuple[list[dict], list[dict], dict]:
    """Candidates on one channel with every per-event measure and its snippet (``_snip``)."""
    filt, sq, nss = nss_row(x, fs, p)
    kept, rejected = nss_events(nss, t, p.low_sd, p.high_sd, p.min_ms, p.max_ms, p.merge_ms)
    fb = (p.freq_band[0], min(p.freq_band[1], fs / 2.5))
    wide = bandpass(remove_line(x, fs, p.line_hz, *fb) if p.line_hz else x, fs, fb[0], fb[1], order=3)
    lfp = bandpass(x, fs, p.sw_band[0], p.sw_band[1], order=3)
    lfpz = _robust_z(lfp)
    hf = _power(x, fs, p.hf_band, p)
    sq_base = float(np.median(sq)) or 1e-12
    hf_base = float(np.median(hf)) if hf is not None else 0.0
    h_sw = int(round(p.sw_win_ms / 1000.0 * fs))
    h_ex = int(round(p.example_ms / 1000.0 * fs))
    allc = sorted(kept + rejected, key=lambda e: e["start"])
    for e in allc:
        a = int(np.searchsorted(t, e["start"]))
        b = int(np.searchsorted(t, e["end"], "right"))
        k = int(np.searchsorted(t, e["peak"]))
        b = max(b, a + 1)
        e["channel"] = name
        e["freq_hz"] = event_frequency(wide, t, a, b, k, fs)
        e["amp_uV"] = float(np.max(np.abs(filt[a:b])))
        band_fold = float(sq[a:b].mean()) / sq_base
        e["band_fold"] = band_fold
        if hf is not None and hf_base > 0:
            e["hf_fold"] = float(hf[a:b].mean()) / hf_base
            e["narrow"] = band_fold / max(e["hf_fold"], 1e-12)
        else:
            e["hf_fold"] = e["narrow"] = float("nan")
        e["sw_z"] = float(_sw_at(lfpz, np.array([k]), h_sw)[0])
        seg = lfp[max(k - h_sw, 0):k + h_sw + 1]
        e["sw_uV"] = float(seg[int(np.argmax(np.abs(seg)))]) if seg.size else float("nan")
        e["line_frac"] = line_fraction(x, k, fs, p.low_hz, p.high_hz, p.line_hz) if p.line_hz else 0.0
        e["_k"] = k
        e["_snip"] = (_snip(x, k, h_ex), _snip(filt, k, h_ex), _snip(lfp, k, h_ex))
    chance = _sw_at(lfpz, _chance_points(p.n_chance, allc, t, rng), h_sw)
    kept = [e for e in allc if "reason" not in e]
    rejected = [e for e in allc if "reason" in e]
    return kept, rejected, {"chance_abs": np.abs(chance)}


def _apply_vetoes(kept: list[dict], rejected: list[dict], p: ScreenParams, noise=None, motion=None):
    still = []
    for e in kept:
        reason = None
        if p.narrow_min and np.isfinite(e["narrow"]) and e["narrow"] < p.narrow_min:
            reason = "broadband"
        elif p.line_hz and e["line_frac"] > p.line_max:
            reason = "line_noise"
        if reason is None and noise is not None:
            nt, nz = noise
            a, b = np.searchsorted(nt, [e["start"], e["end"]])
            e["noise_sd"] = float(np.max(nz[a:max(b, a + 1)]))
            if e["noise_sd"] >= p.noise_sd:
                reason = "reference"
        if reason is None and motion is not None:
            mt, mv = motion
            e["move_z"] = float(np.max(np.interp([e["start"], e["peak"], e["end"]], mt, mv)))
            if e["move_z"] > p.move_z:
                reason = "movement"
        if reason:
            rejected.append({**e, "reason": reason})
        else:
            still.append(e)
    rejected.sort(key=lambda e: e["start"])
    return still, rejected


def _snip(y: np.ndarray, k: int, h: int) -> np.ndarray | None:
    if k - h < 0 or k + h + 1 > y.size:
        return None
    return y[k - h:k + h + 1].astype(np.float32)        # a copy, so the session arrays can be freed


def _summarise(ch: ChannelScreen, ctx: dict, fs: float, duration_s: float, p: ScreenParams) -> None:
    kept = ch.events
    n = len(kept)
    reasons: dict[str, int] = {}
    for e in ch.rejected:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    chance = float(np.mean(ctx["chance_abs"] > p.sw_z)) if ctx["chance_abs"].size else float("nan")
    swz = np.array([e["sw_z"] for e in kept])
    has_sw = np.abs(swz) > p.sw_z
    n_sw = int(has_sw.sum())
    pos, neg = int((swz[has_sw] > 0).sum()), int((swz[has_sw] < 0).sum())
    pol = "+" if pos >= neg else "-"
    pol_cons = max(pos, neg) / n_sw if n_sw else float("nan")
    med = lambda k: float(np.nanmedian([e[k] for e in kept])) if n else float("nan")
    sw_sel = [e["sw_uV"] for e, h in zip(kept, has_sw) if h and np.isfinite(e["sw_uV"])]
    sw_uV = float(np.median(sw_sel)) if sw_sel else float("nan")
    for e in kept + ch.rejected:
        if e.get("_snip") and e["_snip"][0] is not None:
            ch.snippets[round(e["peak"], 4)] = e["_snip"]
    sw_frac = n_sw / n if n else float("nan")
    ch.summary = {
        "n_kept": n, "n_candidates": n + len(ch.rejected), "rejected": reasons,
        "rate_per_min": n / (duration_s / 60.0) if duration_s > 0 else float("nan"),
        "freq_hz": med("freq_hz"), "duration_ms": med("duration") * 1000.0 if n else float("nan"),
        "amp_uV": med("amp_uV"), "narrow": med("narrow"), "shared": med("shared"),
        "sw_frac": sw_frac, "sw_chance": chance,
        "sw_p": binom_sf(n_sw, n, chance) if n and np.isfinite(chance) else float("nan"),
        "sw_polarity": pol if n_sw else "", "sw_polarity_frac": pol_cons, "sw_uV": sw_uV,
        "sw_excess_per_min": (n * (sw_frac - chance)) / (duration_s / 60.0) if n and duration_s > 0 else 0.0,
    }
    ch.summary["flags"] = flags(ch.summary, p)
    ch.summary["verdict"] = verdict(ch.summary, p)
    for e in kept + ch.rejected:
        e.pop("_k", None)
        e.pop("_snip", None)


def flags(s: dict, p: ScreenParams) -> str:
    """Signs that a channel's events are not ripples whatever the sharp-wave test says, measured on
    U3 (2026-12): sharp transients of several mV ring in the band at its low edge (~100 Hz) and carry
    a huge "sharp wave"; common-mode events appear on nearly every channel at once."""
    out = []
    f = s["freq_hz"]
    if s["n_kept"] and np.isfinite(f) and not p.freq_range[0] <= f <= p.freq_range[1]:
        out.append("frequency")
    if p.sw_max_uV and np.isfinite(s["sw_uV"]) and abs(s["sw_uV"]) > p.sw_max_uV:
        out.append("sw_too_large")
    if p.shared_max < 1 and np.isfinite(s["shared"]) and s["shared"] >= p.shared_max:
        out.append("common_mode")
    return ",".join(out)


def verdict(s: dict, p: ScreenParams) -> str:
    """``likely``: at least ``min_events`` kept events, sharp waves more often than chance
    (p < ``p_likely`` and at least twice the chance rate), one polarity for ≥ ``polarity_min`` of
    them, and no :func:`flags` (median frequency inside ``freq_range``, mean sharp wave under
    ``sw_max_uV``, not common-mode). ``possible``: at least half that many events, p < ``p_possible``
    and no flags. ``unlikely`` otherwise; ``no events`` when nothing survived."""
    n = s["n_kept"]
    if n == 0:
        return "no events"
    if s.get("flags"):
        return "unlikely"
    p_sw = s["sw_p"] if np.isfinite(s["sw_p"]) else 1.0
    if (n >= p.min_events and p_sw < p.p_likely and s["sw_frac"] >= 2 * s["sw_chance"]
            and (s["sw_polarity_frac"] or 0) >= p.polarity_min
            and np.isfinite(s["freq_hz"])):
        return "likely"
    if n >= max(1, p.min_events // 2) and p_sw < p.p_possible:
        return "possible"
    return "unlikely"


def rank_key(c: ChannelScreen):
    s = c.summary
    return (VERDICTS.index(s.get("verdict", "no events")), -(s.get("sw_excess_per_min") or 0.0), c.index)


def _mark_shared(chans: list[ChannelScreen], p: ScreenParams) -> None:
    """``shared``: the share of the other channels with a candidate within ``coincide_ms`` of the event."""
    tol = p.coincide_ms / 1000.0
    spans = []
    for c in chans:
        allc = sorted(c.events + c.rejected, key=lambda e: e["start"])
        spans.append((np.array([e["start"] for e in allc]), np.array([e["end"] for e in allc])))
    others = max(len(chans) - 1, 1)
    for i, c in enumerate(chans):
        for e in c.events + c.rejected:
            hits = 0
            for j, (s, en) in enumerate(spans):
                if j == i or not s.size:
                    continue
                k = np.searchsorted(s, e["end"] + tol, "right")       # candidates starting before our end
                if k and np.any(en[:k] >= e["start"] - tol):
                    hits += 1
            e["shared"] = hits / others


# ---------------------------------------------------------------------------
# the screen
# ---------------------------------------------------------------------------

def default_channels(ts: TimeSeries) -> list[str]:
    """Electrode channels (kind ``headstage``), else every channel that is not aux."""
    return ts.headstage_channels() or [n for n, k in zip(ts.names, ts.kinds()) if k != "aux"] or list(ts.names)


def _motion(ts: TimeSeries, p: ScreenParams):
    if not p.aux:
        return None, "off"
    if p.aux == "auto":
        if not ts.aux_channels():
            return None, "no aux channels"
        mz = motion_z(ts, 1.0, 0.5)
    else:
        names = [p.aux] if isinstance(p.aux, str) else list(p.aux)
        from .detect import motion_signal, zscore
        ms = motion_signal(ts, 1.0, 0.5, channels=names)
        mz = None if ms is None else (ms[0], zscore(ms[1], robust=True)[0], {})
    if mz is None:
        return None, "no aux channels"
    return (mz[0], mz[1]), "on"


def screen(ts: TimeSeries, channels: list[str] | None = None, params: ScreenParams | None = None,
           progress: Callable[[float, str], None] | None = None, **overrides) -> ScreenResult:
    """Screen ``channels`` (default: every electrode) one at a time. Keyword overrides set
    :class:`ScreenParams` fields, e.g. ``screen(ts, noise_channel="A_CH28", line_hz=50)``."""
    p = params or ScreenParams()
    if overrides:
        p = ScreenParams(**{**asdict(p), **overrides})
    if not ts.fs:
        raise ValueError("the recording has no sample rate")
    names = list(channels) if channels else default_channels(ts)
    missing = [n for n in names if n not in ts.names]
    if missing:
        raise ValueError(f"not in the recording: {missing}")
    notes: list[str] = []
    rng = np.random.default_rng(p.seed)
    duration = float(ts.duration)
    if p.rate_hz > ts.fs:
        notes.append(f"recording is {ts.fs:g} Hz, below rate_hz {p.rate_hz:g}: used as it is")
    if p.high_hz >= min(ts.fs, p.rate_hz) / 2.5:
        raise ValueError(f"ripple band up to {p.high_hz:g} Hz needs a sample rate above {2.5 * p.high_hz:g} Hz")

    vetoes = {"duration": "on", "broadband": "on" if p.narrow_min else "off",
              "line_noise": "on" if p.line_hz and p.line_max < 1 else "off",
              "reference": "off", "movement": "off", "global": "on" if p.global_frac else "off"}
    noise = None
    if p.noise_channel:
        if p.noise_channel not in ts.names:
            raise ValueError(f"noise channel {p.noise_channel!r} is not in the recording")
        nt, X, fsd = decimated(ts, [p.noise_channel], p.rate_hz)
        noise = (nt, nss_row(np.asarray(X[0], float), fsd, p)[2])
        vetoes["reference"] = f"on ({p.noise_channel})"
    motion, vetoes["movement"] = _motion(ts, p)
    if motion is None and p.aux:
        notes.append("no accelerometer / aux channels: movement veto not applied")

    out: list[ChannelScreen] = []
    ctxs: dict[str, dict] = {}
    fsd = float(ts.fs)
    for b0 in range(0, len(names), max(1, p.batch)):
        group = names[b0:b0 + p.batch]
        if progress:
            progress(b0 / len(names), f"channels {b0 + 1}-{b0 + len(group)} of {len(names)}")
        t, X, fsd = decimated(ts, group, p.rate_hz)
        for j, name in enumerate(group):
            x = np.asarray(X[j], dtype=float)
            kept, rejected, ctx = _channel_events(name, x, t, fsd, p, rng)
            nv = noise if name != p.noise_channel else None
            kept, rejected = _apply_vetoes(kept, rejected, p, nv, motion)
            ch = ChannelScreen(name, ts.index(name), kept, rejected)
            out.append(ch)
            ctxs[name] = ctx                 # the chance distribution; snippets ride on the events
    _mark_shared(out, p)
    if p.global_frac:
        for ch in out:
            still = []
            for e in ch.events:
                if e["shared"] >= p.global_frac:
                    ch.rejected.append({**e, "reason": "global"})
                else:
                    still.append(e)
            ch.events = still
            ch.rejected.sort(key=lambda e: e["start"])
    for ch in out:
        _summarise(ch, ctxs.pop(ch.name), fsd, duration, p)
    if progress:
        progress(1.0, "done")
    return ScreenResult(source=str(ts.source), stream=ts.stream, duration_s=duration, fs=float(ts.fs),
                        params=_jsonable(asdict(p)), channels=out, vetoes=vetoes, notes=notes)


def _jsonable(d):
    if isinstance(d, dict):
        return {k: _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    if isinstance(d, float) and not math.isfinite(d):
        return None
    if isinstance(d, np.generic):
        return _jsonable(d.item())
    return d


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

TABLE_COLUMNS = ["rank", "channel", "verdict", "flags", "n_kept", "rate_per_min", "freq_hz", "duration_ms", "amp_uV",
                 "sw_frac", "sw_chance", "sw_p", "sw_polarity", "sw_polarity_frac", "sw_uV", "narrow",
                 "shared", "n_candidates", "rejected"]


def _fmt(v) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            return "–"
        return f"{v:.2g}" if abs(v) < 0.01 and v else f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"
    if isinstance(v, dict):
        return " ".join(f"{k}:{n}" for k, n in v.items()) or "–"
    return str(v)


def format_table(res: ScreenResult, top: int | None = None) -> str:
    rows = res.table()[:top] if top else res.table()
    cols = TABLE_COLUMNS
    cells = [[_fmt(r.get(c, "")) for c in cols] for r in rows]
    w = [max(len(c), *(len(r[i]) for r in cells)) if cells else len(c) for i, c in enumerate(cols)]
    line = lambda r: "  ".join(s.ljust(w[i]) for i, s in enumerate(r))
    return "\n".join([line(cols)] + [line(r) for r in cells])


def write_tables(res: ScreenResult, out_dir: str | Path) -> dict[str, Path]:
    """``channels.csv`` (ranked summary), ``events.csv`` (every candidate with its measures) and ``screen.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"channels": out_dir / "channels.csv", "events": out_dir / "events.csv", "json": out_dir / "screen.json"}
    with open(paths["channels"], "w", newline="") as f:
        w = csv.DictWriter(f, TABLE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in res.table():
            w.writerow({**r, "rejected": " ".join(f"{k}:{n}" for k, n in r["rejected"].items())})
    ev_cols = ["channel", "start", "peak", "end", "duration", "score", "freq_hz", "amp_uV", "sw_z", "sw_uV", "narrow",
               "band_fold", "hf_fold", "line_frac", "shared", "noise_sd", "move_z", "reason"]
    with open(paths["events"], "w", newline="") as f:
        w = csv.DictWriter(f, ev_cols, extrasaction="ignore")
        w.writeheader()
        for c in res.channels:
            for e in sorted(c.events + c.rejected, key=lambda e: e["start"]):
                w.writerow({**e, "reason": e.get("reason", "")})
    paths["json"].write_text(json.dumps(_jsonable(res.to_dict())))
    return paths


VERDICT_COLOURS = {"likely": "#1b9e77", "possible": "#d95f02", "unlikely": "#9e9e9e", "no events": "#d0d0d0"}


def write_report(res: ScreenResult, out_dir: str | Path, title: str | None = None, detail: int = 8) -> Path:
    """Tables plus an ``index.html``: the ranked table, a per-channel overview, and for the ``detail``
    best-ranked channels (and every ``likely`` one) the largest single events and the distributions of
    frequency and sharp-wave z. ``browse.html`` beside it steps through every event."""
    from .report import Report
    out_dir = Path(out_dir)
    write_tables(res, out_dir)
    write_browser(res, out_dir)
    rep = Report(title or f"SWR channel screen · {Path(res.source).name or res.source}", out_dir,
                 params={**res.params, "_source": res.source, "stream": res.stream,
                         "duration_s": round(res.duration_s, 1), "vetoes": res.vetoes})
    counts = {v: sum(c.summary["verdict"] == v for c in res.channels) for v in VERDICTS}
    rep.section("Verdict", " · ".join(f"{v}: {n}" for v, n in counts.items() if n)
                + (" — " + "; ".join(res.notes) if res.notes else ""))
    rep.html('<p><a href="browse.html"><b>Browse every event →</b></a> one event at a time, per channel, '
             'kept and rejected (← → event, ↑ ↓ channel).</p>')
    rows = [{c: _fmt(r.get(c, "")) for c in TABLE_COLUMNS} for r in res.table()]
    rep.table(rows, caption="Channels ranked by verdict, then by the rate of events carrying a sharp wave "
                            "above chance. channels.csv / events.csv hold the numbers.", title="Ranked channels")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        rep.text("matplotlib is not installed: no figures (install the 'plots' extra).")
        return rep.write()
    rep.figure(_overview_figure(res, plt), "overview",
               caption="Per channel in recorded order: kept events per minute (bar colour = verdict), share of "
                       "events with a sharp wave against chance, and median event frequency.", title="Overview")
    plt.close("all")
    ranked = res.ranked()
    show = [c for c in ranked if c.summary["verdict"] == "likely"]
    show += [c for c in ranked[:detail] if c not in show and c.summary["n_kept"]]
    rep.section("Channels", "Best-ranked channels: the largest single events and the distributions of their measures. "
                "Every event is in browse.html.")
    for c in show:
        fig = _channel_figure(c, res, plt)
        s = c.summary
        rep.figure(fig, f"ch_{c.name}", title=f"{c.name} · {s['verdict']}",
                   caption=f"{s['n_kept']} events ({_fmt(s['rate_per_min'])}/min), {_fmt(s['freq_hz'])} Hz, "
                           f"{_fmt(s['duration_ms'])} ms; sharp wave in {_fmt(100 * s['sw_frac'])} % vs "
                           f"{_fmt(100 * s['sw_chance'])} % by chance (p = {_fmt(s['sw_p'])}), polarity "
                           f"{s['sw_polarity'] or '–'} ({_fmt(100 * (s['sw_polarity_frac'] or 0))} %).")
        plt.close(fig)
    return rep.write()


def _overview_figure(res: ScreenResult, plt):
    chans = sorted(res.channels, key=lambda c: c.index)
    x = np.arange(len(chans))
    names = [c.name for c in chans]
    fig, ax = plt.subplots(3, 1, figsize=(max(8, 0.32 * len(chans) + 2), 7.5), sharex=True)
    ax[0].bar(x, [c.summary["rate_per_min"] for c in chans],
              color=[VERDICT_COLOURS[c.summary["verdict"]] for c in chans])
    ax[0].set_ylabel("events / min")
    for v, col in VERDICT_COLOURS.items():
        ax[0].bar([], [], color=col, label=v)
    ax[0].legend(fontsize=8, ncol=4, frameon=False)
    ax[1].bar(x, [100 * (c.summary["sw_frac"] if np.isfinite(c.summary["sw_frac"]) else 0) for c in chans],
              color="#4c72b0", label="events with sharp wave")
    ax[1].plot(x, [100 * c.summary["sw_chance"] for c in chans], "k_", ms=12, mew=2, label="chance")
    ax[1].set_ylabel("sharp wave %")
    ax[1].legend(fontsize=8, frameon=False)
    ax[2].plot(x, [c.summary["freq_hz"] for c in chans], "o", color="#55a868")
    ax[2].axhspan(*res.params["freq_range"], color="#55a868", alpha=0.08)
    ax[2].set_ylabel("median freq (Hz)")
    ax[2].set_xticks(x, names, rotation=90, fontsize=7)
    fig.tight_layout()
    return fig


def _channel_figure(c: ChannelScreen, res: ScreenResult, plt):
    """Distributions of frequency and sharp-wave z, and the largest single events (no averaging)."""
    big = [e for e in sorted(c.events, key=lambda e: -e["score"]) if round(e["peak"], 4) in c.snippets][:res.params["n_examples"]]
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, max(len(big), 2))
    half = max(1, gs.ncols // 2)
    a1 = fig.add_subplot(gs[0, :half])
    f = [e["freq_hz"] for e in c.events if np.isfinite(e["freq_hz"])]
    a1.hist(f, bins=np.arange(80, 305, 10), color="#55a868")
    a1.set_xlabel("event frequency (Hz)")
    a1.set_title("frequency", fontsize=9)
    a2 = fig.add_subplot(gs[0, half:])
    z = [e["sw_z"] for e in c.events]
    a2.hist(z, bins=np.linspace(-8, 8, 33), color="#4c72b0")
    for sgn in (-1, 1):
        a2.axvline(sgn * res.params["sw_z"], color="k", ls=":", lw=0.8)
    a2.set_xlabel("sharp-wave z at event")
    a2.set_title("sharp wave", fontsize=9)
    for i, e in enumerate(big):
        x, rip, lfp = c.snippets[round(e["peak"], 4)]
        a = fig.add_subplot(gs[1, i])
        lx = (np.arange(x.size) - x.size // 2) / (x.size // 2 or 1) * res.params["example_ms"]
        a.plot(lx, x, color="k", lw=0.5)
        a.plot(lx, lfp, color="#c44e52", lw=1.0)
        a.plot(lx, np.asarray(rip) * 2 - 3 * np.std(x), color="#dd8452", lw=0.5)
        a.axvspan((e["start"] - e["peak"]) * 1000, (e["end"] - e["peak"]) * 1000, color="#dd8452", alpha=0.1, lw=0)
        a.set_title(f"{e['peak']:.2f} s · {e['score']:.0f} SD", fontsize=7)
        a.set_yticks([])
        a.tick_params(labelsize=6)
    fig.suptitle(f"{c.name}  ·  {c.summary['verdict']}   (black wideband, red 2–40 Hz, orange ripple band ×2; "
                 f"every event in browse.html)", fontsize=10)
    fig.tight_layout()
    return fig


def _b64_int16(arrs: list[np.ndarray]) -> tuple[list[str], float]:
    import base64
    m = max(float(np.max(np.abs(a))) for a in arrs) or 1.0
    scale = m / 32000.0
    return [base64.b64encode(np.round(np.asarray(a) / scale).astype("<i2").tobytes()).decode() for a in arrs], scale


BROWSE_FIELDS = ("start", "peak", "end", "duration", "score", "freq_hz", "amp_uV", "sw_z", "sw_uV", "narrow",
                 "shared", "line_frac", "noise_sd", "move_z", "reason")


def browse_data(res: ScreenResult) -> dict:
    """What browse.html embeds: per channel (ranked) its summary and its events with int16 snippets."""
    p = res.params
    chans = []
    for c in res.ranked():
        def pick(evs, cap):
            evs = [e for e in evs if round(e["peak"], 4) in c.snippets]
            if len(evs) > cap:
                evs = sorted(evs, key=lambda e: -e["score"])[:cap]
            return sorted(evs, key=lambda e: e["peak"])
        evs = []
        for e in pick(c.events, p["max_browse"]) + pick(c.rejected, p["max_browse_rejected"]):
            enc, scale = _b64_int16(list(c.snippets[round(e["peak"], 4)]))
            evs.append({**{k: _jsonable(e.get(k)) for k in BROWSE_FIELDS if k in e}, "w": enc[0], "r": enc[1],
                        "l": enc[2], "k": scale})
        evs.sort(key=lambda e: e["peak"])
        chans.append({"name": c.name, "summary": _jsonable({k: v for k, v in c.summary.items()}),
                      "n_kept_total": len(c.events), "n_rejected_total": len(c.rejected), "events": evs})
    return {"source": res.source, "stream": res.stream, "duration_s": res.duration_s, "half_ms": p["example_ms"],
            "band": [p["low_hz"], p["high_hz"]], "sw_band": p["sw_band"], "channels": chans}


def write_browser(res: ScreenResult, out_dir: str | Path, name: str = "browse.html") -> Path:
    """A self-contained page to step through every event, one at a time (no averaging)."""
    out = Path(out_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(browse_data(res), separators=(",", ":")).replace("</", "<\\/")
    out.write_text(BROWSE_HTML.replace("/*DATA*/null", data), encoding="utf-8")
    return out


BROWSE_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SWR events</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e3e3e6;--sel:#e8f0fe;--wide:#1d1d1f;--rip:#d9661f;--lfp:#c0392b;
--span:rgba(217,102,31,.12);--likely:#1b9e77;--possible:#d95f02;--unlikely:#9e9e9e;--none:#c8c8c8;--rej:#b0413e}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#e8e8ea;--muted:#9a9aa0;--line:#2c2c30;--sel:#24324a;
--wide:#e8e8ea;--rip:#f0904a;--lfp:#ff6b5e;--span:rgba(240,144,74,.16)}}
*{box-sizing:border-box}body{margin:0;font:13px/1.4 -apple-system,system-ui,sans-serif;background:var(--bg);color:var(--fg);
height:100vh;display:grid;grid-template-columns:230px 250px 1fr;grid-template-rows:auto 1fr}
header{grid-column:1/4;padding:8px 12px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header b{font-size:14px}.muted{color:var(--muted)}
.list{overflow:auto;border-right:1px solid var(--line)}
.row{padding:4px 10px;cursor:pointer;display:flex;gap:6px;align-items:center;border-bottom:1px solid var(--line);white-space:nowrap}
.row.sel{background:var(--sel)}.dot{width:9px;height:9px;border-radius:50%;flex:none}
.row .n{margin-left:auto;color:var(--muted);font-variant-numeric:tabular-nums}
.rej{color:var(--rej)}
main{position:relative;display:flex;flex-direction:column;min-width:0}
#plotwrap{position:relative;flex:1;min-height:300px}canvas{position:absolute;inset:0;width:100%;height:100%}
#meas{padding:8px 12px;border-top:1px solid var(--line);display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:2px 12px;font-variant-numeric:tabular-nums}
label{white-space:nowrap}select,input{font:inherit}
</style></head><body>
<header><b id="title"></b><span class="muted" id="src"></span>
<label><input type="checkbox" id="showrej"> rejected events</label>
<label>sort <select id="sort"><option value="peak">time</option><option value="score">score</option><option value="sw_z">sharp-wave z</option><option value="freq_hz">frequency</option></select></label>
<label>scale <select id="scale"><option value="event">per event</option><option value="channel">fixed per channel</option></select></label>
<label>ripple × <select id="rgain"><option>1</option><option selected>2</option><option>5</option><option>10</option></select></label>
<span class="muted">← → event · ↑ ↓ channel · r rejected</span></header>
<div class="list" id="chans"></div><div class="list" id="evs"></div>
<main><div id="plotwrap"><canvas id="cv"></canvas></div><div id="meas"></div></main>
<script>
const D=/*DATA*/null;
const S={ch:0,ev:0,rej:false,sort:"peak",scale:"event",rgain:2};
const $=id=>document.getElementById(id);
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function dec(b,k){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);
 const a=new Int16Array(u.buffer),o=new Float32Array(a.length);for(let i=0;i<a.length;i++)o[i]=a[i]*k;return o}
const vcol={likely:"--likely",possible:"--possible",unlikely:"--unlikely","no events":"--none"};
function f(v,d=1){return v==null||Number.isNaN(v)?"–":(typeof v==="number"?v.toFixed(d):v)}
function events(){const c=D.channels[S.ch];let e=c.events.filter(x=>S.rej||!x.reason);
 const k=S.sort;e=e.slice().sort((a,b)=>k==="peak"?a.peak-b.peak:k==="sw_z"?Math.abs(b.sw_z)-Math.abs(a.sw_z):(b[k]??-1e9)-(a[k]??-1e9));return e}
function chanScale(c){if(c._sc)return c._sc;const m=c.events.filter(e=>!e.reason).map(e=>e.k*32000).sort((a,b)=>a-b);
 c._sc=m.length?m[Math.floor(m.length*0.9)]:1;return c._sc}
function renderChans(){const el=$("chans");el.innerHTML="";D.channels.forEach((c,i)=>{const s=c.summary,r=document.createElement("div");
 r.className="row"+(i===S.ch?" sel":"");r.innerHTML=`<span class="dot" style="background:var(${vcol[s.verdict]})"></span><span>${c.name}</span>`
 +`<span class="muted">${s.verdict}${s.flags?" ("+s.flags+")":""}</span><span class="n">${s.n_kept}</span>`;
 r.onclick=()=>{S.ch=i;S.ev=0;update()};el.appendChild(r)});}
function renderEvs(){const el=$("evs"),ev=events();el.innerHTML="";const c=D.channels[S.ch];
 const hd=document.createElement("div");hd.className="row muted";hd.textContent=`${ev.length} shown · ${c.n_kept_total} kept, ${c.n_rejected_total} rejected`+(c.events.length<c.n_kept_total+c.n_rejected_total?" (largest kept)":"");el.appendChild(hd);
 ev.forEach((e,i)=>{const r=document.createElement("div");r.className="row"+(i===S.ev?" sel":"")+(e.reason?" rej":"");
 r.innerHTML=`<span>${e.peak.toFixed(3)} s</span><span class="muted">${f(e.score,0)} SD · ${f(e.freq_hz,0)} Hz</span><span class="n">${e.reason||(Math.abs(e.sw_z)>=3?"SW "+(e.sw_z>0?"+":"−"):"")}</span>`;
 r.onclick=()=>{S.ev=i;update()};el.appendChild(r)});const s=el.querySelectorAll(".row.sel")[0];if(s)s.scrollIntoView({block:"nearest"})}
function draw(){const cv=$("cv"),r=cv.getBoundingClientRect(),dpr=devicePixelRatio||1;cv.width=r.width*dpr;cv.height=r.height*dpr;
 const g=cv.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,r.width,r.height);
 const ev=events()[S.ev],c=D.channels[S.ch];g.fillStyle=css("--muted");g.font="12px system-ui";
 if(!ev){g.fillText("no events on this channel",20,30);$("meas").innerHTML="";return}
 const w=dec(ev.w,ev.k),rp=dec(ev.r,ev.k),l=dec(ev.l,ev.k),n=w.length,H=D.half_ms,L=50,R=r.width-12,T=10,B=r.height-28;
 const X=i=>L+(R-L)*i/(n-1),tx=ms=>L+(R-L)*(ms+H)/(2*H);
 const panels=[{y:w,c:"--wide",lab:"wideband µV",o:l,oc:"--lfp"},{y:rp.map(v=>v*S.rgain),c:"--rip",lab:`${D.band[0]}–${D.band[1]} Hz ×${S.rgain}`},{y:l,c:"--lfp",lab:`${D.sw_band[0]}–${D.sw_band[1]} Hz µV`}];
 const ph=(B-T)/panels.length;
 g.fillStyle=css("--span");g.fillRect(tx((ev.start-ev.peak)*1000),T,tx((ev.end-ev.peak)*1000)-tx((ev.start-ev.peak)*1000),B-T);
 g.strokeStyle=css("--line");g.beginPath();g.moveTo(tx(0),T);g.lineTo(tx(0),B);g.stroke();
 const fixed=S.scale==="channel"?chanScale(c):null;
 panels.forEach((p,j)=>{const y0=T+ph*j,mid=y0+ph/2;let m=fixed||Math.max(...p.y.map(Math.abs))||1;if(p.o&&!fixed)m=Math.max(m,...p.o.map(Math.abs));
  const Y=v=>mid-v/m*(ph/2-4);g.strokeStyle=css("--line");g.beginPath();g.moveTo(L,mid);g.lineTo(R,mid);g.stroke();
  const line=(y,col,lw)=>{g.strokeStyle=css(col);g.lineWidth=lw;g.beginPath();for(let i=0;i<n;i++){const yy=Y(Math.max(-m,Math.min(m,y[i])));i?g.lineTo(X(i),yy):g.moveTo(X(i),yy)}g.stroke()};
  line(p.y,p.c,0.8);if(p.o)line(p.o,p.oc,1.4);g.lineWidth=1;
  g.fillStyle=css("--muted");g.fillText(p.lab,L+4,y0+12);g.textAlign="right";g.fillText("±"+m.toFixed(0),L-4,y0+12);g.textAlign="left"});
 g.fillStyle=css("--muted");g.textAlign="center";for(let ms=-H;ms<=H;ms+=50)g.fillText(ms,tx(ms),B+16);g.fillText("ms from ripple peak",tx(0),B+27);g.textAlign="left";
 const s=c.summary,fields=[["time",f(ev.peak,3)+" s"],["score",f(ev.score)+" SD"],["frequency",f(ev.freq_hz,0)+" Hz"],["duration",f(ev.duration*1000,0)+" ms"],
 ["ripple amp",f(ev.amp_uV,0)+" µV"],["sharp wave",f(ev.sw_z)+" z, "+f(ev.sw_uV,0)+" µV"],["narrow band",f(ev.narrow)],["shared",f(ev.shared,2)],
 ["line frac",f(ev.line_frac,2)],["movement z",f(ev.move_z)],["reference SD",f(ev.noise_sd)],["status",ev.reason?"rejected: "+ev.reason:"kept"]];
 $("meas").innerHTML=fields.map(([a,b])=>`<div><span class="muted">${a}</span> ${b}</div>`).join("")
 +`<div style="grid-column:1/-1" class="muted">${c.name}: ${s.verdict}${s.flags?" ("+s.flags+")":""} · ${s.n_kept} kept, ${f(s.rate_per_min)}/min, ${f(s.freq_hz,0)} Hz · sharp wave in ${f(100*s.sw_frac,0)} % vs ${f(100*s.sw_chance,0)} % chance (p ${s.sw_p==null?"–":s.sw_p.toExponential(1)}), polarity ${s.sw_polarity||"–"}</div>`}
function update(){const n=events().length;S.ev=Math.max(0,Math.min(S.ev,n-1));renderChans();renderEvs();draw();
 history.replaceState(null,"",`#ch=${encodeURIComponent(D.channels[S.ch].name)}&ev=${S.ev}&rej=${+S.rej}&sort=${S.sort}`)}
$("title").textContent="SWR events · "+D.source.split("/").slice(-4).join("/");$("src").textContent=`${D.stream} · ${(D.duration_s/60).toFixed(1)} min · ±${D.half_ms} ms around each peak`;
const h=new URLSearchParams(location.hash.slice(1));if(h.get("ch")){const i=D.channels.findIndex(c=>c.name===h.get("ch"));if(i>=0)S.ch=i}
S.ev=+(h.get("ev")||0);S.rej=h.get("rej")==="1";S.sort=h.get("sort")||"peak";$("showrej").checked=S.rej;$("sort").value=S.sort;
$("showrej").onchange=e=>{S.rej=e.target.checked;S.ev=0;update()};$("sort").onchange=e=>{S.sort=e.target.value;S.ev=0;update()};
$("scale").onchange=e=>{S.scale=e.target.value;draw()};$("rgain").onchange=e=>{S.rgain=+e.target.value;draw()};
addEventListener("keydown",e=>{if(e.target.tagName==="SELECT")return;const k=e.key;
 if(k==="ArrowRight"||k==="l"){S.ev++;update()}else if(k==="ArrowLeft"||k==="h"){S.ev--;update()}
 else if(k==="ArrowDown"||k==="j"){S.ch=Math.min(S.ch+1,D.channels.length-1);S.ev=0;update()}
 else if(k==="ArrowUp"||k==="k"){S.ch=Math.max(S.ch-1,0);S.ev=0;update()}
 else if(k==="r"){S.rej=!S.rej;$("showrej").checked=S.rej;S.ev=0;update()}else return;e.preventDefault()});
addEventListener("resize",draw);matchMedia("(prefers-color-scheme: dark)").addEventListener("change",draw);update();
</script></body></html>
"""


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def find_recordings(folder: Path) -> list[Path]:
    """Every Open Ephys recording folder (holding ``structure.oebin``) under ``folder``, sorted."""
    return sorted({p.parent for p in folder.rglob("structure.oebin")})


def pick_stream(rec: Path, prefer: str | None = None) -> str | None:
    """``prefer`` when given; else the first broadband stream with samples; else the first non-empty one."""
    if prefer:
        return prefer
    meta = json.loads((rec / "structure.oebin").read_text())
    conts = meta.get("continuous", [])
    def nonempty(c):
        d = rec / "continuous" / c["folder_name"] / "continuous.dat"
        return d.exists() and d.stat().st_size > 0
    ok = [c for c in conts if nonempty(c)]
    broad = [c for c in ok if "broadband" in c["folder_name"].lower()]
    pick = (broad or ok or conts or [{}])[0]
    return pick.get("folder_name")


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    if p.exists():
        return p
    from .paths import data
    return data(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ephys-swr-screen",
                                 description="Screen every channel for sharp-wave ripples, no probe map needed.")
    ap.add_argument("path", help="a recording, a file (.npy/.npz/.csv), or a folder of recordings; "
                                 "relative paths are tried under the data root too")
    ap.add_argument("--stream", help="Open Ephys stream (default: the broadband stream)")
    ap.add_argument("--channels", help="comma list (default: every electrode channel)")
    ap.add_argument("--fs", type=float, help="sample rate, for .npy input")
    ap.add_argument("--out", help="output folder (default: <recording>/dataanalyzer/[<stream>/]swr_screen)")
    ap.add_argument("--band", default="120,200", help="ripple band, Hz (default 120,200)")
    ap.add_argument("--high-sd", type=float, default=5.0)
    ap.add_argument("--low-sd", type=float, default=2.0)
    ap.add_argument("--line-hz", type=float, default=60.0, help="mains frequency to notch in band; 0 = off")
    ap.add_argument("--noise-channel", help="a contact without ripples, for the reference veto")
    ap.add_argument("--aux", default="auto", help="aux channels for the movement veto: auto, none, or a comma list")
    ap.add_argument("--narrow-min", type=float, default=3.0, help="broadband veto; 0 = off")
    ap.add_argument("--global-frac", type=float, help="reject events co-detected on at least this share of channels")
    ap.add_argument("--min-s", type=float, default=0.0, help="skip recordings shorter than this")
    ap.add_argument("--detail", type=int, default=8, help="channels drawn in detail in the report")
    ap.add_argument("--no-report", action="store_true", help="tables only, no figures")
    a = ap.parse_args(argv)
    from . import io
    root = _resolve(a.path)
    recs = [root] if root.is_file() or (root / "structure.oebin").exists() else find_recordings(root)
    if root.is_dir() and not recs:
        print(f"no recordings under {root}", file=sys.stderr)
        return 1
    lo, hi = (float(v) for v in a.band.split(","))
    aux = None if a.aux == "none" else "auto" if a.aux == "auto" else a.aux.split(",")
    params = ScreenParams(low_hz=lo, high_hz=hi, high_sd=a.high_sd, low_sd=a.low_sd, line_hz=a.line_hz,
                          noise_channel=a.noise_channel, aux=aux, narrow_min=a.narrow_min, global_frac=a.global_frac)
    summary = []
    for rec in recs:
        try:
            ts = io.load(rec, fs=a.fs) if rec.is_file() else io.load(rec, stream=pick_stream(rec, a.stream))
        except Exception as exc:              # noqa: BLE001 - report and carry on with the others
            print(f"skip {rec}: {exc}", file=sys.stderr)
            continue
        if ts.duration < a.min_s:
            print(f"skip {rec}: {ts.duration:.0f} s")
            continue
        chans = a.channels.split(",") if a.channels else None
        print(f"\n== {rec}  [{ts.stream or ts.source}]  {ts.duration:.0f} s, {len(chans or default_channels(ts))} channels")
        res = screen(ts, chans, params)
        from .detect import results_dir
        if a.out:
            out = Path(a.out) / rec.relative_to(root) if len(recs) > 1 else Path(a.out)
        else:
            out = results_dir(ts, "swr_screen")
        if a.no_report:
            write_tables(res, out)
            write_browser(res, out)
        else:
            write_report(res, out, detail=a.detail)
        print(format_table(res, top=12))
        print(f"-> {out}")
        for r in res.table():
            summary.append({"recording": str(rec), **{k: r[k] for k in TABLE_COLUMNS if k != "rejected"}})
    if len(recs) > 1 and a.out and summary:
        p = Path(a.out) / "all_recordings.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        print(f"\nall recordings -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
