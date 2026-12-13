"""Ripple detectors from the Eden-Kramer lab's ``ripple_detection`` package (Kay, Karlsson, Roumis).

Optional: ``pip install "ephys-core[ekl]"``. The package's band-pass (150-250 Hz, Frank-lab FIR) is
designed for 1500 Hz, so :func:`ekl_detect` takes LFP at 1500 Hz as it comes (``decimate_session(ts,
names, 1500.0)`` from a 30 kHz recording) and builds a matching Remez filter for any other rate.

The three detectors differ in how they combine channels: **Kay** (2016) sums the squared ripple band
over channels, smooths and z-scores that one trace; **Karlsson** (2009) thresholds each channel's
envelope separately and merges; **Roumis** averages the per-channel z-scored envelopes. All extend an
event from the threshold crossing outwards until the trace returns to its mean (the package's
``extend_threshold_to_mean``), keep events of at least ``minimum_duration`` and, given a speed trace,
drop those while the animal moves faster than ``speed_threshold`` (cm/s). Pass ``speed=None`` to
skip that gate (the speed is then zero everywhere).
"""
from __future__ import annotations

import numpy as np

__all__ = ["METHODS", "ekl_detect"]

METHODS = ("Kay", "Karlsson", "Roumis")


def ekl_detect(t: np.ndarray, X: np.ndarray, fs: float, method: str = "Kay", speed: np.ndarray | None = None,
               speed_threshold: float = 4.0, **kw) -> list[dict]:
    """Events (``start``, ``end``, ``peak`` (the midpoint: the package does not report the time of the
    maximum), ``duration``, ``max_zscore``, ``mean_zscore``, ``max_speed``) from one of
    :data:`METHODS`. ``X`` is (n_channels, n) raw LFP on time ``t`` (s); ``kw`` goes to the detector
    (``zscore_threshold``, ``minimum_duration``, ``smoothing_sigma``, ``close_ripple_threshold`` ...)."""
    try:
        import ripple_detection as rd
        from scipy.signal import filtfilt
    except ImportError as err:          # pragma: no cover - optional dependency
        raise ImportError('ekl_detect needs the ripple_detection package: pip install "ephys-core[ekl]"') from err
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    data = np.asarray(X, dtype=float).T
    if np.isclose(fs, 1500.0):
        filt = rd.filter_ripple_band(data, sampling_frequency=fs)
    else:
        b, a = rd.ripple_bandpass_filter(fs)
        filt = filtfilt(b, a, data, axis=0)
    t = np.asarray(t, dtype=float)
    sp = np.zeros_like(t) if speed is None else np.nan_to_num(np.asarray(speed, dtype=float), nan=0.0)
    fn = getattr(rd, f"{method}_ripple_detector")
    df = fn(t, filt, sp, fs, speed_threshold=speed_threshold if speed is not None else np.inf, **kw)
    out = []
    for _, r in df.iterrows():
        s, e = float(r["start_time"]), float(r["end_time"])
        out.append({"start": s, "end": e, "peak": (s + e) / 2.0, "duration": e - s, "score": float(r["max_zscore"]),
                    "max_zscore": float(r["max_zscore"]), "mean_zscore": float(r["mean_zscore"]),
                    "max_speed": float(r["max_speed"])})
    return out
