"""Movement from a head-mounted accelerometer, and a movement gate for event detections.

Ripple detectors fire falsely during movement: chewing, grooming and running put broadband EMG and
connector noise into the ripple band. A head accelerometer measures that movement directly, and it
can be read online, so a detection can be vetoed before a stimulus goes out.

``dynamic_acceleration``
    |acc - gravity| per sample. Gravity is a low-pass of the raw acceleration (``gravity_hz``),
    computed causally by default (a running filter that only uses the past), so the same number is
    available online. The magnitude does not depend on how the sensor is mounted.
``window_mean``
    Mean of a per-sample signal in ``[time - before, time + after]`` for many event times at once
    (cumulative sums; ``after = 0`` keeps it causal).
``movement_gate``
    Keep an event when the mean dynamic acceleration over the preceding ``window_s`` is below
    ``threshold`` (m/s^2). Returns the boolean keep mask and the score.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

def dynamic_acceleration(acc: np.ndarray, fs: float, gravity_hz: float = 1.0, causal: bool = True) -> np.ndarray:
    """|acc - low-passed acc| per sample; ``acc`` is (n, 3) in m/s^2 including gravity."""
    acc = np.asarray(acc, float)
    sos = butter(2, gravity_hz, "low", fs=fs, output="sos")
    if causal:
        # start the filter at rest on the first sample, so the first second is not a false transient
        zi = np.stack([np.outer(z, acc[0]) for z in sosfilt_zi(sos)])
        g, _ = sosfilt(sos, acc, axis=0, zi=zi)
    else:
        g = sosfiltfilt(sos, acc, axis=0)
    return np.linalg.norm(acc - g, axis=1)


def window_mean(t: np.ndarray, x: np.ndarray, times, before: float, after: float = 0.0) -> np.ndarray:
    """Mean of ``x`` (sampled at ``t``) over ``[time - before, time + after]``; NaN where no sample falls in it."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    times = np.atleast_1d(np.asarray(times, float))
    c = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
    n = np.r_[0, np.cumsum(np.isfinite(x))]
    i0 = np.searchsorted(t, times - before, "left")
    i1 = np.searchsorted(t, times + after, "right")
    cnt = n[i1] - n[i0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (c[i1] - c[i0]) / np.maximum(cnt, 1), np.nan)


def movement_gate(times, t: np.ndarray, acc: np.ndarray, fs: float, threshold: float, window_s: float = 0.5,
                  gravity_hz: float = 1.0, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(keep, score): keep events whose mean dynamic acceleration over the last ``window_s`` is below
    ``threshold``. With ``causal=False`` gravity is zero-phase and the window is centred on the event.
    Events with no accelerometer samples in the window are kept (score NaN)."""
    dyn = dynamic_acceleration(acc, fs, gravity_hz, causal)
    after = 0.0 if causal else window_s / 2
    before = window_s if causal else window_s / 2
    score = window_mean(t, dyn, times, before, after)
    keep = ~(score >= threshold)
    return keep, score
