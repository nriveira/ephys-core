"""Whole-session signal helpers shared by the analysis repos.

Merged from ``swr_analysis.signal`` so there is one implementation of each step. Filters are the ones in
:mod:`ephys_core.analysis` (zero-phase Butterworth, ``axis`` aware); this module adds what the SWR
analyses build on top of them:

- :func:`ripple_band` - mains harmonics notched out, then the ripple band-pass
- :func:`lowpass`, :func:`smooth`, :func:`robust_z`
- :func:`fill_gap` - bridge a stimulus artefact with a smooth cubic before filtering
- :func:`decimate_session` - every named channel low-passed and decimated in chunks, artefacts blanked first
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .analysis import bandpass, remove_line
from .io import TimeSeries

__all__ = ["bandpass", "lowpass", "notch_harmonics", "ripple_band", "smooth", "robust_z", "fill_gap",
           "decimate_session", "decimate_minmax"]


def lowpass(x: np.ndarray, fs: float, high: float, order: int = 8, axis: int = -1) -> np.ndarray:
    """Zero-phase Butterworth low-pass (order 8 by default, the anti-alias filter used before decimating)."""
    return bandpass(x, fs, None, high, order=order, axis=axis)


def notch_harmonics(x: np.ndarray, fs: float, low: float, high: float, line_hz: float = 60.0,
                    width_hz: float = 3.0, axis: int = -1) -> np.ndarray:
    """Zero-phase notches at every mains harmonic between ``low`` and ``high`` (180 and 240 Hz for
    150-250). A 60 Hz notch upstream leaves 180 Hz in the middle of the ripple band."""
    return remove_line(x, fs, line_hz=line_hz, low=low, high=high, width_hz=width_hz, axis=axis)


def ripple_band(x: np.ndarray, fs: float, low: float = 150.0, high: float = 250.0, line_hz: float = 60.0,
                order: int = 3, axis: int = -1) -> np.ndarray:
    """Ripple band with the mains harmonics inside it notched out first."""
    y = notch_harmonics(np.asarray(x, float), fs, low, high, line_hz, axis=axis)
    return bandpass(y, fs, low, high, order=order, axis=axis)


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average over ``n`` samples, O(n); at the edges it averages over what is there
    (unlike :func:`ephys_core.analysis.moving_average`, which pads with the edge value)."""
    y = np.asarray(y, float)
    if n <= 1:
        return y
    c = np.cumsum(np.r_[0.0, y])
    h = n // 2
    i = np.arange(y.size)
    lo = np.clip(i - h, 0, y.size)
    hi = np.clip(i + h + 1, 0, y.size)
    return (c[hi] - c[lo]) / (hi - lo)


def robust_z(y: np.ndarray, sel: np.ndarray | None = None) -> np.ndarray:
    """(y - median) / (1.4826 * MAD), the statistics taken over ``y[sel]`` when given."""
    y = np.asarray(y, float)
    s = y if sel is None else y[sel]
    m = np.median(s)
    d = 1.4826 * np.median(np.abs(s - m))
    return (y - m) / (d or 1.0)


def fill_gap(Y: np.ndarray, j0: int, j1: int, fit: int = 30, axis: int = 0) -> None:
    """Replace samples ``j0..j1`` (inclusive, along ``axis``) in place by a cubic that meets the signal and
    its slope on both sides. Each side's value and slope come from a straight-line fit over ``fit``
    samples, so noise does not set them. A straight line instead would leave corners where the gap meets
    a steep wave, and corners put power into the ripple band."""
    Y_ = np.moveaxis(Y, axis, 0)
    n = Y_.shape[0]
    j0, j1 = max(j0, fit), min(j1, n - fit - 1)
    if j1 < j0:
        return
    u = np.arange(fit, dtype=float)
    A = np.c_[np.ones(fit), u]

    def line(seg):
        return np.linalg.lstsq(A, seg.reshape(fit, -1), rcond=None)[0]

    a = line(Y_[j0 - fit:j0])
    b = line(Y_[j1 + 1:j1 + 1 + fit])
    y0, m0 = a[0] + a[1] * (fit - 1), a[1]          # left side, at sample j0 - 1
    y1, m1 = b[0], b[1]                               # right side, at sample j1 + 1
    L = j1 - j0 + 2
    s = (np.arange(1, L) / L)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    fill = h00 * y0 + h10 * L * m0 + h01 * y1 + h11 * L * m1
    Y_[j0:j1 + 1] = fill.reshape((L - 1,) + Y_.shape[1:])


def decimate_session(ts: TimeSeries, names: list[str] | None = None, target_hz: float = 1250.0,
                     chunk_s: float = 20.0, blank: np.ndarray | None = None,
                     progress: Callable[[float], None] | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """(t, X, fs): every named channel (default: the headstage channels) low-passed (order-8 Butterworth at
    0.4 x the new rate, zero phase) and decimated by an integer factor, in time chunks with 1 s of overlap.
    ``X`` is channels x samples, float32. ``blank`` is an (n, 2) array of time intervals (s) bridged with
    :func:`fill_gap` on the full-rate signal *before* the low-pass, so a stimulus artefact does not ring
    into the decimated data."""
    if ts.fs is None:
        raise ValueError("decimate_session needs a regular sample rate")
    names = list(names) if names is not None else ts.headstage_channels()
    q = max(int(round(ts.fs / target_hz)), 1)
    fs = ts.fs / q
    step, pad = max(int(chunk_s * ts.fs) // q * q, q), int(ts.fs)
    bl = None if blank is None or len(blank) == 0 else ts.index_of(np.asarray(blank, float).reshape(-1, 2))
    fit = max(int(ts.fs / 1000), 2)
    out = []
    for a in range(0, ts.n, step):
        lo, hi = max(a - pad, 0), min(a + step + pad, ts.n)
        Y = ts.block(lo, hi, names)
        if bl is not None:
            for i0, i1 in bl[(bl[:, 1] > lo) & (bl[:, 0] < hi)]:
                fill_gap(Y, int(i0) - lo, int(i1) - lo, fit, axis=0)
        if q > 1:
            Y = lowpass(Y, ts.fs, 0.4 * fs, order=8, axis=0)
        first = a - lo
        out.append(Y[first:first + min(step, ts.n - a):q])
        if progress:
            progress(min((a + step) / ts.n, 1.0))
    X = np.concatenate(out, 0).T.astype(np.float32)
    t = ts.t[::q][:X.shape[1]]
    return t, X, fs


def decimate_minmax(x: np.ndarray, y: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the min and max of each bucket so spikes survive downsampling. NaN gaps are preserved."""
    n = x.size
    if n <= max_points or max_points < 4:
        return x, y
    stride = int(math.ceil(n / (max_points // 2)))
    n_buckets = int(math.ceil(n / stride))
    pad = stride * n_buckets - n                       # always < stride, so no bucket is empty
    ypad = np.concatenate([y, np.full(pad, np.nan)]).reshape(n_buckets, stride)
    nan = np.isnan(ypad)
    lo = np.argmin(np.where(nan, np.inf, ypad), axis=1) + np.arange(n_buckets) * stride
    hi = np.argmax(np.where(nan, -np.inf, ypad), axis=1) + np.arange(n_buckets) * stride
    idx = np.unique(np.concatenate([lo, hi]))
    idx = idx[idx < n]
    return x[idx], y[idx]
