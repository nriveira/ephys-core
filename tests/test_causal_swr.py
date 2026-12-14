import numpy as np
import pytest

from ephys_core.causal_swr import causal_bandpass, causal_hilbert_power, detect_causal


def _data(seed=0, fs=1250.0, dur=60.0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fs)
    sig = rng.normal(0, 10, t.size); noi = rng.normal(0, 10, t.size)
    rip = [10.0, 20.0, 30.0, 45.0]
    for r in rip:                                  # 180 Hz... avoid mains: 165 Hz, 50 ms ripples, signal only
        m = (t >= r) & (t < r + 0.05)
        sig[m] += 60 * np.sin(2 * np.pi * 165 * (t[m] - r)) * np.hanning(m.sum())
    m = (t >= 40.0) & (t < 40.1)                   # broadband burst on both channels (EMG-like)
    b = rng.normal(0, 80, m.sum()); sig[m] += b; noi[m] += b
    return t, sig, noi, rip, fs


def _acc(dur=60.0, move=(29.0, 31.0)):
    ta = np.arange(0, dur, 0.01); rng = np.random.default_rng(1)
    acc = np.tile([0.0, 9.81, 0.0], (ta.size, 1)) + rng.normal(0, 0.05, (ta.size, 3))
    m = (ta >= move[0]) & (ta < move[1]); acc[m] += rng.normal(0, 4, (m.sum(), 3))
    return ta, acc


def test_hilbert_power_of_a_sinusoid_is_flat():
    fs = 1250.0; t = np.arange(0, 2, 1 / fs); x = np.sin(2 * np.pi * 200 * t)
    p, delay = causal_hilbert_power(causal_bandpass(x, fs, line_hz=None), fs)
    s = p[t > 0.5]
    assert np.std(s) / np.mean(s) < 0.1 and 2 < delay < 15


def test_detects_ripples_and_vetoes():
    t, sig, noi, rip, fs = _data(); ta, acc = _acc()
    r = detect_causal(t, sig, fs, noise=noi, acc=acc, acc_t=ta, acc_fs=100.0, threshold_sd=4)
    ev = r["events"]
    for x in rip:                                  # every ripple found, detection within its 50 ms
        hits = [e for e in ev if x <= e["t"] <= x + 0.05]
        assert hits, x
    burst = [e for e in ev if 40.0 <= e["t"] <= 40.1]
    assert burst and all("noise" in (e["veto"] or "") for e in burst)
    moving = [e for e in ev if 30.0 <= e["t"] <= 30.05]
    assert moving and all("movement" in (e["veto"] or "") for e in moving)
    kept = [e for e in ev if e["veto"] is None]
    assert {round(x) for x in rip if x != 30.0} <= {round(e["t"]) for e in kept}


def test_noise_channel_must_differ():
    t, sig, _, _, fs = _data()
    with pytest.raises(ValueError):
        detect_causal(t, sig, fs, noise=sig.copy())


def test_causal():
    t, sig, _, _, fs = _data()
    a = detect_causal(t, sig, fs, calib=(0, 25))["z"]
    s2 = sig.copy(); s2[t >= 35] += 500 * np.sin(2 * np.pi * 200 * t[t >= 35])
    b = detect_causal(t, s2, fs, calib=(0, 25))["z"]
    assert np.allclose(a[t < 35], b[t < 35])
