"""Laminar localization ("where am I") and event-triggered CSD for linear / staggered probes.

Everything works on a depth-ordered LFP matrix
``X`` (n_channels, n_samples), shallow -> deep, with ``depth_um`` per row, so it
does not depend on any one recording format.

Profiles used to place the probe in the CA1 layers:

* ``psd_profile`` / ``band_power``  power per channel in any band (theta, gamma,
  ripple) over chunks selected by a mask (e.g. immobile vs moving).
* ``theta_profile``  theta amplitude, phase lag and coherence against a
  reference channel; CA1 theta shrinks to a minimum near/below pyramidale and
  flips phase (~180 deg) between oriens/pyramidale and radiatum/l-m.
* ``event_band_power``  per-event, per-channel band power (ripple band during
  SWRs), relative to the session median: the ripple maximum marks pyramidale.
* ``triggered`` / ``trough_align``  event-aligned stacks of any signal (sharp-wave LFP, CSD,
  MUA); ripple-band averages aligned to the deepest ripple trough.
* ``mua_envelope`` / ``threshold_crossings``  multi-unit activity from the wide-band signal
  (500-5000 Hz rectified, common-median referenced): largest in pyramidale.
* ``auc``  per-channel separability of labelled true vs false events, the
  direct test of which channel a ripple detector should read.
* ``csd`` / ``column_csd``  second spatial derivative; ``column_csd`` handles
  two staggered columns (A1x32-Poly2) by computing each column at its own
  pitch and interleaving, which avoids gain differences between columns
  showing up as alternating fake sinks/sources.
* ``locate_layers``  combines the profiles into a pyramidale estimate with the
  evidence from each.

Sign convention for CSD: sinks negative, units µV/mm² (no conductivity).
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy import fft as sp_fft

# ---------------------------------------------------------------------------
# filtering helpers
# ---------------------------------------------------------------------------


def bandpass(X: np.ndarray, fs: float, lo: float | None, hi: float | None, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band/low/high-pass along the last axis."""
    if lo and hi:
        sos = sps.butter(order, [lo, hi], "bandpass", fs=fs, output="sos")
    elif hi:
        sos = sps.butter(order, hi, "lowpass", fs=fs, output="sos")
    elif lo:
        sos = sps.butter(order, lo, "highpass", fs=fs, output="sos")
    else:
        return np.asarray(X, float)
    return sps.sosfiltfilt(sos, X, axis=-1)


def analytic(X: np.ndarray) -> np.ndarray:
    n = X.shape[-1]
    return sps.hilbert(X, sp_fft.next_fast_len(n), axis=-1)[..., :n]


def chunk_mask(mask: np.ndarray | None, n: int, chunk: int, min_frac: float = 0.9) -> np.ndarray:
    """Which of the n // chunk consecutive chunks are (mostly) inside ``mask``."""
    nc = n // chunk
    if mask is None:
        return np.ones(nc, bool)
    m = np.asarray(mask[: nc * chunk], float).reshape(nc, chunk).mean(1)
    return m >= min_frac


# ---------------------------------------------------------------------------
# spectral profiles
# ---------------------------------------------------------------------------


def psd_profile(X: np.ndarray, fs: float, mask: np.ndarray | None = None, chunk_s: float = 2.0,
                max_chunks: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean Hann-windowed periodogram per channel over the chunks inside ``mask``.
    Returns (f, P (n_ch, n_f) in µV²/Hz, n_chunks used)."""
    chunk = int(round(chunk_s * fs))
    keep = np.flatnonzero(chunk_mask(mask, X.shape[1], chunk))
    if keep.size > max_chunks:
        keep = np.sort(np.random.default_rng(seed).choice(keep, max_chunks, replace=False))
    win = np.hanning(chunk)
    scale = 1.0 / (fs * (win ** 2).sum())
    f = np.fft.rfftfreq(chunk, 1 / fs)
    P = np.zeros((X.shape[0], f.size))
    for k in keep:
        seg = X[:, k * chunk:(k + 1) * chunk]
        seg = seg - seg.mean(1, keepdims=True)
        P += np.abs(np.fft.rfft(seg * win, axis=1)) ** 2 * scale
    P[:, 1:-1] *= 2
    return f, P / max(keep.size, 1), int(keep.size)


def band_power(f: np.ndarray, P: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    sel = (f >= band[0]) & (f < band[1])
    trap = getattr(np, "trapezoid", None) or np.trapz
    return trap(P[:, sel], f[sel], axis=1)


def theta_profile(X: np.ndarray, fs: float, ref: int, band=(6.0, 10.0), mask: np.ndarray | None = None) -> dict:
    """Theta amplitude (mean Hilbert envelope), phase lag vs channel ``ref`` (deg, positive = leads)
    and coherence |<z z_ref*>| / sqrt(<|z|²><|z_ref|²>) over the samples in ``mask``."""
    Z = analytic(bandpass(X, fs, *band))
    if mask is not None:
        Z = Z[:, mask[: Z.shape[1]]]
    zr = Z[ref]
    cross = (Z * np.conj(zr)).mean(1)
    coh = np.abs(cross) / np.sqrt((np.abs(Z) ** 2).mean(1) * (np.abs(zr) ** 2).mean())
    return {"amp": np.abs(Z).mean(1), "phase_deg": np.degrees(np.angle(cross)), "coherence": coh,
            "n_samples": int(Z.shape[1]), "band": list(band), "ref": int(ref)}


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------


def event_index(t: np.ndarray, times) -> np.ndarray:
    return np.clip(np.searchsorted(t, np.asarray(times, float)), 0, len(t) - 1)


def triggered(X: np.ndarray, t: np.ndarray, times, pre_s: float, post_s: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(t_rel, stack (n_events, n_ch, n_samples)); events too close to the edges are dropped
    (their rows are NaN so indices still line up with ``times``)."""
    n_pre, n_post = int(round(pre_s * fs)), int(round(post_s * fs))
    idx = event_index(t, times)
    out = np.full((len(idx), X.shape[0], n_pre + n_post + 1), np.nan)
    for k, i in enumerate(idx):
        if i - n_pre >= 0 and i + n_post + 1 <= X.shape[1]:
            out[k] = X[:, i - n_pre:i + n_post + 1]
    return np.arange(-n_pre, n_post + 1) / fs, out


def event_band_power(power: np.ndarray, t: np.ndarray, times, half_s: float, fs: float,
                     reference: np.ndarray | None = None) -> np.ndarray:
    """Mean of ``power`` (n_ch, n_samples, e.g. squared ripple envelope) within ±half_s of each event,
    divided by ``reference`` per channel (default: session median). Returns (n_events, n_ch)."""
    ref = np.median(power, axis=1) if reference is None else reference
    h = int(round(half_s * fs))
    idx = event_index(t, times)
    out = np.empty((len(idx), power.shape[0]))
    for k, i in enumerate(idx):
        out[k] = power[:, max(i - h, 0):i + h + 1].mean(1)
    return out / ref[None, :]


def auc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Per-column ROC AUC that a positive scores above a negative (Mann-Whitney U / n1 n2).
    pos (n_pos, n_cols), neg (n_neg, n_cols); NaNs are ignored."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos = pos[:, None] if pos.ndim == 1 else pos
    neg = neg[:, None] if neg.ndim == 1 else neg
    out = np.full(pos.shape[1], np.nan)
    for j in range(pos.shape[1]):
        a, b = pos[:, j], neg[:, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size and b.size:
            r = rankdata(np.concatenate([a, b]))
            out[j] = (r[: a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size)
    return out


# ---------------------------------------------------------------------------
# multi-unit activity
# ---------------------------------------------------------------------------


def mua_envelope(raw: np.ndarray, fs: float, band=(500.0, 5000.0), smooth_ms: float = 5.0,
                 common_median: bool = True, out_fs: float = 1000.0) -> tuple[np.ndarray, float]:
    """Rectified, smoothed high-frequency power (n_ch, n) of a wide-band block (n_ch, n) in µV,
    after subtracting the across-channel median (removes EMG / common-mode noise).
    Returns (envelope at ~out_fs, its fs)."""
    x = raw - np.median(raw, axis=0, keepdims=True) if common_median else raw
    hp = bandpass(x, fs, *band)
    e = np.abs(hp)
    n = max(int(round(smooth_ms * 1e-3 * fs)), 1)
    k = np.ones(n) / n
    e = sps.fftconvolve(e, k[None, :], mode="same", axes=1)
    step = max(int(round(fs / out_fs)), 1)
    return e[:, ::step], fs / step


def threshold_crossings(hp: np.ndarray, mad: np.ndarray, k: float = 4.5) -> np.ndarray:
    """Boolean (n_ch, n-1): negative-going crossings of -k * MAD noise in high-passed data."""
    return np.diff((hp < -k * np.asarray(mad)[:, None]).astype(np.int8), axis=1) == 1


def noise_mad(hp: np.ndarray) -> np.ndarray:
    """Robust noise SD per channel (median |x| / 0.6745)."""
    return np.median(np.abs(hp), axis=1) / 0.6745


# ---------------------------------------------------------------------------
# CSD
# ---------------------------------------------------------------------------


def csd(phi: np.ndarray, spacing_um: float, smooth: bool = True) -> np.ndarray:
    """phi (n_ch, ...) shallow -> deep, µV. Second spatial derivative with Vaknin edge padding and
    optional 3-point Hamming smoothing across depth. µV/mm², sinks negative."""
    phi = np.asarray(phi, float)
    if phi.shape[0] < 3:
        return np.zeros_like(phi)
    if smooth:
        p = np.concatenate([phi[:1], phi, phi[-1:]])
        phi = 0.23 * p[:-2] + 0.54 * p[1:-1] + 0.23 * p[2:]
    p = np.concatenate([phi[:1], phi, phi[-1:]])
    return -(p[:-2] - 2 * p[1:-1] + p[2:]) / spacing_um ** 2 * 1e6


def column_csd(phi: np.ndarray, col: np.ndarray, spacing_um: float, smooth: bool = True) -> np.ndarray:
    """CSD of a staggered multi-column probe: each column at its own pitch (``spacing_um`` is the
    pitch within a column), results put back in the input row order."""
    out = np.empty_like(np.asarray(phi, float))
    for c in np.unique(col):
        rows = np.flatnonzero(col == c)
        out[rows] = csd(phi[rows], spacing_um, smooth)
    return out


def interpolate_rows(rows: np.ndarray, bad_idx) -> np.ndarray:
    """Replace bad rows by linear interpolation between the nearest good rows (depth order)."""
    out = np.array(rows, float, copy=True)
    bad = set(int(i) for i in bad_idx)
    good = [i for i in range(rows.shape[0]) if i not in bad]
    for i in sorted(bad):
        a = max((g for g in good if g < i), default=None)
        b = min((g for g in good if g > i), default=None)
        if a is not None and b is not None:
            w = (i - a) / (b - a)
            out[i] = (1 - w) * rows[a] + w * rows[b]
        else:
            out[i] = rows[a if a is not None else b]
    return out


def column_gains(X: np.ndarray, col: np.ndarray, bad_idx=()) -> np.ndarray:
    """Per-channel gain estimate relative to the depth neighbours in the *other* column: the
    regression slope of each channel on the mean of its two interleaved neighbours, for slow LFP
    that is nearly constant over 25 µm. Returns gains (n_ch,), 1 = matches neighbours."""
    n = X.shape[0]
    g = np.ones(n)
    bad = set(int(i) for i in bad_idx)
    for i in range(n):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < n and j not in bad and col[j] != col[i]]
        if i in bad or not nb:
            continue
        ref = X[nb].mean(0)
        g[i] = float(np.dot(X[i], ref) / np.dot(ref, ref))
    return g


# ---------------------------------------------------------------------------
# layer assignment
# ---------------------------------------------------------------------------


def peak_depth(values: np.ndarray, depth: np.ndarray, valid: np.ndarray | None = None, smooth_um: float = 25.0) -> float:
    """Depth of the maximum of a (boxcar-smoothed over ±smooth_um) profile, with parabolic refinement."""
    v = np.where(valid if valid is not None else True, values, np.nan).astype(float)
    sm = np.array([np.nanmean(v[np.abs(depth - d) <= smooth_um]) for d in depth])
    i = int(np.nanargmax(sm))
    if 0 < i < len(sm) - 1 and np.all(np.isfinite(sm[i - 1:i + 2])):
        y0, y1, y2 = sm[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return float(depth[i] + np.clip(off, -1, 1) * (depth[i + 1] - depth[i]))
    return float(depth[i])


def crossing_depth(values: np.ndarray, depth: np.ndarray, level: float, valid: np.ndarray | None = None,
                   from_top: bool = True) -> float | None:
    """First depth (from the top) where a profile crosses ``level``, linearly interpolated."""
    ok = np.ones_like(values, bool) if valid is None else valid
    v, d = values[ok], depth[ok]
    s = np.sign(v - level)
    idx = np.flatnonzero(s[:-1] * s[1:] < 0)
    if not idx.size:
        return None
    i = idx[0] if from_top else idx[-1]
    w = (level - v[i]) / (v[i + 1] - v[i])
    return float(d[i] + w * (d[i + 1] - d[i]))


def locate_layers(depth: np.ndarray, evidence: dict[str, float | None], weights: dict[str, float] | None = None,
                  layer_um: dict[str, tuple[float, float]] | None = None) -> dict:
    """Combine pyramidale depth estimates (``evidence``: name -> depth or None) into one value
    (weighted median) and lay out approximate CA1 layers around it. ``layer_um`` gives each layer's
    extent relative to the pyramidale centre (rat dorsal CA1 defaults)."""
    weights = weights or {}
    items = [(v, weights.get(k, 1.0)) for k, v in evidence.items() if v is not None and np.isfinite(v)]
    if not items:
        return {"pyramidale_um": None, "evidence": evidence}
    v = np.array([a for a, _ in items]); w = np.array([b for _, b in items])
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    pyr = float(v[o][np.searchsorted(cw, 0.5)])
    layer_um = layer_um or {"cortex / alveus": (-np.inf, -200.0), "oriens": (-200.0, -30.0),
                            "pyramidale": (-30.0, 30.0), "radiatum": (30.0, 380.0),
                            "lacunosum-moleculare": (380.0, 500.0)}
    layers = {}
    for name, (a, b) in layer_um.items():
        sel = (depth - pyr >= a) & (depth - pyr < b)
        layers[name] = [float(x) for x in depth[sel]]
    return {"pyramidale_um": pyr, "spread_um": float(v.max() - v.min()), "evidence": evidence,
            "layers": layers}


def column_rows(col: np.ndarray) -> dict:
    """{column id: row indices (shallow -> deep)}."""
    return {int(c): np.flatnonzero(col == c) for c in np.unique(col)}


def interpolate_bad_by_column(rows: np.ndarray, col: np.ndarray, bad_idx) -> np.ndarray:
    """Interpolate bad rows from good rows of the same column (keeps column gains apart)."""
    out = np.array(rows, float, copy=True)
    bad = set(int(i) for i in bad_idx)
    for c, r in column_rows(col).items():
        local_bad = [k for k, i in enumerate(r) if i in bad]
        if local_bad:
            out[r] = interpolate_rows(rows[r], local_bad)
    return out


def trough_align(band: np.ndarray, t: np.ndarray, times, search_s: float, fs: float) -> np.ndarray:
    """Shift each event time to the deepest trough of ``band`` (1-D, filtered ripple band of the
    reference channel) within ±search_s: the usual alignment for ripple-band CSD averages."""
    idx = event_index(t, times)
    h = int(round(search_s * fs))
    out = np.empty(len(idx))
    for k, i in enumerate(idx):
        lo = max(i - h, 0)
        out[k] = t[lo + int(np.argmin(band[lo:i + h + 1]))]
    return out


# ---------------------------------------------------------------------------
# independent components of laminar LFP (pathway-specific generators)
# ---------------------------------------------------------------------------


def fastica(X: np.ndarray, n_components: int, max_iter: int = 1000, tol: float = 1e-6, seed: int = 0) -> dict:
    """Symmetric FastICA (logcosh contrast) of X (n_channels, n_samples), numpy only.

    Returns {"mixing": A (n_channels, k), "unmixing": W (k, n_channels), "sources": S (k, n_samples),
    "mean": per-channel mean, "explained": fraction of variance kept by the PCA step, "n_iter": ...}
    with X - mean ≈ A @ S. Each component is scaled so its spatial map (column of A) peaks at +1 at
    its largest-magnitude channel; S is then in the units of X at that channel. This is the
    "spatial ICA" used to split laminar LFP into pathway-specific generators (each input pathway
    has a fixed voltage profile across depth, its activation varies in time)."""
    X = np.asarray(X, float)
    mu = X.mean(1, keepdims=True)
    Xc = X - mu
    C = Xc @ Xc.T / Xc.shape[1]
    ev, E = np.linalg.eigh(C)
    order = np.argsort(ev)[::-1]
    ev, E = ev[order], E[:, order]
    k = int(n_components)
    K = (E[:, :k] / np.sqrt(ev[:k])).T                       # whitening (k, n_ch)
    Z = K @ Xc
    rng = np.random.default_rng(seed)
    W = np.linalg.qr(rng.normal(size=(k, k)))[0]

    def sym(W):
        s, u = np.linalg.eigh(W @ W.T)
        return u @ np.diag(1 / np.sqrt(s)) @ u.T @ W

    W = sym(W)
    for it in range(max_iter):
        G = np.tanh(W @ Z)
        W1 = sym(G @ Z.T / Z.shape[1] - np.diag((1 - G ** 2).mean(1)) @ W)
        lim = np.max(np.abs(np.abs(np.einsum("ij,ij->i", W1, W)) - 1))
        W = W1
        if lim < tol:
            break
    U = W @ K                                                # unmixing (k, n_ch)
    A = np.linalg.pinv(U)                                    # mixing (n_ch, k)
    S = U @ Xc
    for j in range(k):                                       # scale: map peaks at +1
        i = int(np.argmax(np.abs(A[:, j])))
        s = A[i, j]
        A[:, j] /= s; S[j] *= s; U[j] *= s
    return {"mixing": A, "unmixing": U, "sources": S, "mean": mu[:, 0],
            "explained": float(ev[:k].sum() / ev.sum()), "n_iter": it + 1}


def component_variance(A: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Variance each component contributes to the data (summed over channels)."""
    return (A ** 2).sum(0) * S.var(1)
