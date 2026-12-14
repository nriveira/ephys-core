import numpy as np

from ephys_core.motion import dynamic_acceleration, movement_gate, window_mean


def _acc(fs=100.0, dur=20.0, move=(8.0, 12.0), seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fs)
    up = np.array([0.3, 0.9, 0.3]); up /= np.linalg.norm(up)
    acc = 9.81 * up + rng.normal(0, 0.05, (t.size, 3))
    m = (t >= move[0]) & (t < move[1])
    acc[m] += rng.normal(0, 3.0, (m.sum(), 3))
    return t, acc, fs


def test_dynamic_acceleration_rest_vs_move():
    t, acc, fs = _acc()
    for causal in (True, False):
        d = dynamic_acceleration(acc, fs, causal=causal)
        assert np.median(d[(t > 2) & (t < 7)]) < 0.3
        assert np.median(d[(t > 9) & (t < 11)]) > 2.0


def test_causal_does_not_see_the_future():
    t, acc, fs = _acc()
    d = dynamic_acceleration(acc, fs, causal=True)
    acc2 = acc.copy(); acc2[t >= 15] += 50.0
    d2 = dynamic_acceleration(acc2, fs, causal=True)
    assert np.allclose(d[t < 15], d2[t < 15])


def test_window_mean():
    t = np.arange(10.0); x = t.copy(); x[3] = np.nan
    assert window_mean(t, x, [5.0], 2.0)[0] == 4.5            # 3 is NaN: mean of 4, 5
    assert np.isnan(window_mean(t, x, [50.0], 1.0)[0])
    assert window_mean(t, x, [5.0], 1.0, 1.0)[0] == 5.0


def test_movement_gate():
    t, acc, fs = _acc()
    keep, score = movement_gate([5.0, 10.0, 12.2, 16.0, 99.0], t, acc, fs, threshold=1.0)
    assert keep.tolist() == [True, False, False, True, True]  # 12.2 s: the last 0.5 s was moving; 99 s: no data, kept
    assert np.isnan(score[-1])
