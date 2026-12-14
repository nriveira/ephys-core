"""A causal (online-capable) ripple detector with a noise-channel veto and an accelerometer veto.

Every step uses only past samples, so the same computation can run sample by sample in a closed-loop
system. Pipeline:

1. **Causal Butterworth bandpass** (``band``, ``order``; single pass, ``sosfilt``) of the signal channel,
   with optional causal notches at the mains harmonics inside the band (``line_hz``).
2. **Hilbert power.** A true Hilbert transform needs the future, so an FIR Hilbert transformer
   (``hilbert_taps``, odd, designed with ``remez``) gives the quadrature part, and the bandpassed signal
   delayed by the same ``(taps - 1) / 2`` samples is the in-phase part: power = I² + Q². The power is then
   smoothed by a trailing (causal) moving average of ``smooth_ms``. Total extra delay is reported as
   ``delay_ms`` (FIR group delay + half the smoothing window).
3. **Threshold.** Power is z-scored with the mean and SD of a calibration stretch (``calib``, seconds of the
   recording; default the whole recording, which an online system would replace with its calibration
   period). A **detection** is the first sample whose z reaches ``threshold_sd``; a new detection needs the
   power to have fallen back below the mean, and ``refractory_ms`` after the previous detection.
   Each event also gets ``start`` (the last upward crossing of the mean before the detection: what the
   detector could only know afterwards) and ``end`` (the next fall below the mean).
4. **Noise veto.** The same bandpass and Hilbert power on a *different* channel (one that should not see
   ripples: a cortical contact, a reference, an EMG lead). Vetoed when its z at the detection sample is at
   least ``noise_threshold_sd``: broadband muscle and movement noise reach every contact, ripples do not.
5. **Accelerometer veto.** Vetoed when the head's dynamic acceleration (|acc − gravity|, causal) averaged
   over the ``acc_window_s`` before the detection is at least ``acc_threshold`` m/s² (``ephys_core.motion``).

``detect_causal`` returns *every* threshold crossing with the veto measures and a ``veto`` field
(``None``, ``"noise"``, ``"movement"`` or ``"noise+movement"``), so one run scores all combinations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, iirnotch, remez, sosfilt, tf2sos

from .motion import dynamic_acceleration, window_mean


@dataclass
class CausalRippleParams:
    band: tuple[float, float] = (150.0, 250.0)
    order: int = 4                       # Butterworth order of each side (sosfilt bandpass)
    line_hz: float | None = 60.0         # causal notches at mains harmonics inside the band; None = off
    hilbert_taps: int | None = None      # odd; default ≈ 12 ms of samples
    smooth_ms: float = 8.0
    threshold_sd: float = 4.0
    refractory_ms: float = 50.0
    calib: tuple[float, float] | None = None
    noise_threshold_sd: float = 2.0
    acc_threshold: float = 1.2           # m/s²
    acc_window_s: float = 0.5
    acc_gravity_hz: float = 1.0


def causal_bandpass(x: np.ndarray, fs: float, band=(150.0, 250.0), order: int = 4, line_hz: float | None = 60.0) -> np.ndarray:
    x = np.asarray(x, float)
    if line_hz:
        for h in np.arange(line_hz, band[1] + line_hz, line_hz):
            if band[0] - 20 <= h <= band[1] + 20 and h < fs / 2:
                b, a = iirnotch(h, 30.0, fs=fs)
                x = sosfilt(tf2sos(b, a), x)
    return sosfilt(butter(order, band, "bandpass", fs=fs, output="sos"), x)


def hilbert_fir(fs: float, band=(150.0, 250.0), taps: int | None = None) -> np.ndarray:
    """FIR Hilbert transformer (odd length) flat over ``band``."""
    n = taps or int(2 * round(0.006 * fs) + 1)
    if n % 2 == 0:
        n += 1
    lo, hi = 0.4 * band[0], min(fs / 2 - 0.4 * band[0], 2.2 * band[1])
    return remez(n, [lo, hi], [1.0], type="hilbert", fs=fs)


def causal_hilbert_power(y: np.ndarray, fs: float, band=(150.0, 250.0), taps: int | None = None,
                         smooth_ms: float = 8.0) -> tuple[np.ndarray, float]:
    """(power, delay_ms): I² + Q² of the band signal ``y`` with a trailing moving average."""
    h = hilbert_fir(fs, band, taps); d = (h.size - 1) // 2
    q = np.convolve(y, h)[: y.size]
    i = np.r_[np.zeros(d), y[: y.size - d]]
    p = i * i + q * q
    w = max(int(round(smooth_ms / 1000 * fs)), 1)
    c = np.r_[0.0, np.cumsum(p)]
    k = np.arange(1, p.size + 1)
    sm = (c[k] - c[np.maximum(k - w, 0)]) / np.minimum(k, w)
    return sm, 1000 * (d + (w - 1) / 2) / fs


def _z(p: np.ndarray, t: np.ndarray, calib) -> tuple[np.ndarray, float, float]:
    m = np.ones(p.size, bool) if calib is None else (t >= calib[0]) & (t < calib[1])
    mu, sd = float(np.mean(p[m])), float(np.std(p[m]))
    return (p - mu) / sd, mu, sd


def detect_causal(t: np.ndarray, signal: np.ndarray, fs: float, noise: np.ndarray | None = None,
                  acc: np.ndarray | None = None, acc_t: np.ndarray | None = None, acc_fs: float | None = None,
                  params: CausalRippleParams | None = None, **kw) -> dict:
    """Run the causal detector. ``signal``/``noise`` are 1-D traces on time base ``t`` (s, rate ``fs``);
    ``acc`` is (n, 3) m/s² including gravity on ``acc_t`` (rate ``acc_fs``). Returns
    ``{"events": [...], "z": signal z, "noise_z": ..., "params": ..., "delay_ms": ...}``."""
    P = params or CausalRippleParams(**kw)
    t = np.asarray(t, float); signal = np.asarray(signal, float)
    if noise is not None:
        noise = np.asarray(noise, float)
        if noise.shape != signal.shape:
            raise ValueError("noise channel must be sampled like the signal channel")
        if np.array_equal(noise, signal):
            raise ValueError("the noise channel must be a different channel from the signal channel")
    pw, delay = causal_hilbert_power(causal_bandpass(signal, fs, P.band, P.order, P.line_hz), fs, P.band, P.hilbert_taps, P.smooth_ms)
    z, mu, sd = _z(pw, t, P.calib)
    nz = None
    if noise is not None:
        npw, _ = causal_hilbert_power(causal_bandpass(noise, fs, P.band, P.order, P.line_hz), fs, P.band, P.hilbert_taps, P.smooth_ms)
        nz = _z(npw, t, P.calib)[0]
    above = z >= P.threshold_sd; pos = z > 0
    up = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    rise = np.flatnonzero(pos[1:] & ~pos[:-1]) + 1          # upward crossings of the mean
    fall = np.flatnonzero(~pos[1:] & pos[:-1]) + 1
    ref = int(round(P.refractory_ms / 1000 * fs))
    det, last_end = [], -1
    for i in up:
        if i <= last_end or (det and i - det[-1] < ref):
            continue
        j = np.searchsorted(fall, i); e = int(fall[j]) if j < fall.size else z.size - 1
        det.append(i); last_end = e
    det = np.array(det, int)
    acc_score = None
    if acc is not None and det.size:
        dyn = dynamic_acceleration(acc, acc_fs, P.acc_gravity_hz, causal=True)
        acc_score = window_mean(acc_t, dyn, t[det], P.acc_window_s, 0.0)
    events = []
    for k, i in enumerate(det):
        j = np.searchsorted(rise, i, "right") - 1; s = int(rise[j]) if j >= 0 else 0
        jf = np.searchsorted(fall, i); e = int(fall[jf]) if jf < fall.size else z.size - 1
        pk = s + int(np.argmax(z[s:e + 1]))
        ev = {"t": float(t[i]), "start": float(t[s]), "end": float(t[e]), "peak_t": float(t[pk]), "peak_z": float(z[pk]),
              "noise_z": None if nz is None else float(nz[i]),
              "acc": None if acc_score is None else (None if np.isnan(acc_score[k]) else float(acc_score[k]))}
        v = []
        if ev["noise_z"] is not None and ev["noise_z"] >= P.noise_threshold_sd:
            v.append("noise")
        if ev["acc"] is not None and ev["acc"] >= P.acc_threshold:
            v.append("movement")
        ev["veto"] = "+".join(v) or None
        events.append(ev)
    return {"events": events, "z": z, "noise_z": nz, "params": asdict(P), "delay_ms": delay, "power_mean": mu, "power_sd": sd}
