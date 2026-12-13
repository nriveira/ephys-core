"""Tests for ephys_core.laminar: depth profiles, CSD on staggered columns, layer assignment."""
from __future__ import annotations

import numpy as np
import pytest

from ephys_core import laminar as lam

FS = 1250.0


def test_csd_of_quadratic_potential_is_constant():
    z = np.arange(16) * 25.0
    phi = (z ** 2 / 1000.0)[:, None] * np.ones((1, 5))
    c = lam.csd(phi, 25.0, smooth=False)
    assert np.allclose(c[1:-1], -2 / 1000.0 * 1e6)   # -d2phi/dz2 in µV/mm²


def test_column_csd_ignores_gain_difference_between_columns():
    depth = np.arange(32) * 25.0
    col = np.arange(32) % 2
    phi = np.exp(-((depth - 400) / 120) ** 2)[:, None] * np.ones((1, 3))
    phi_gain = phi * np.where(col == 1, 0.75, 1.0)[:, None]      # one column records 25 % smaller
    # interleaved at 25 µm, the gain step between neighbours becomes a fake source/sink bigger than the real CSD
    err = lam.csd(phi_gain, 25.0, smooth=False) - lam.csd(phi, 25.0, smooth=False)
    assert np.abs(err).max() > np.abs(lam.csd(phi, 25.0, smooth=False)).max()
    # per column, each column's CSD is just scaled by its own gain
    pc, pc_true = lam.column_csd(phi_gain, col, 50.0, smooth=False), lam.column_csd(phi, col, 50.0, smooth=False)
    assert np.allclose(pc[col == 0], pc_true[col == 0]) and np.allclose(pc[col == 1], 0.75 * pc_true[col == 1])


def test_theta_profile_finds_phase_reversal_and_null():
    t = np.arange(0, 20, 1 / FS)
    depth = np.arange(20) * 50.0
    w = np.tanh((600 - depth) / 100)                         # +1 above 600 µm, -1 below, 0 at 600
    rng = np.random.default_rng(0)
    X = w[:, None] * 100 * np.sin(2 * np.pi * 8 * t)[None, :] + rng.normal(0, 5, (20, t.size))
    th = lam.theta_profile(X, FS, 0)
    assert abs(th["phase_deg"][0]) < 5 and abs(abs(th["phase_deg"][-1]) - 180) < 10
    assert abs(lam.peak_depth(-th["amp"], depth) - 600) <= 50
    assert abs(lam.crossing_depth(np.abs(th["phase_deg"]), depth, 90.0) - 600) <= 50


def test_auc_and_event_power():
    assert lam.auc(np.array([3.0, 4, 5]), np.array([1.0, 2, 3.5]))[0] == pytest.approx(8 / 9)
    t = np.arange(0, 10, 1 / FS)
    P = np.ones((2, t.size)); P[1, (t > 5) & (t < 5.02)] = 11
    r = lam.event_band_power(P, t, [5.01, 2.0], 0.01, FS)
    assert r[0, 1] > 5 and r[1, 1] == pytest.approx(1) and np.allclose(r[:, 0], 1)


def test_triggered_and_trough_align():
    t = np.arange(0, 2, 1 / FS)
    x = np.zeros(t.size); x[np.searchsorted(t, 1.004)] = -5
    assert lam.trough_align(x, t, [1.0], 0.01, FS)[0] == pytest.approx(1.004, abs=1e-3)
    tr, st = lam.triggered(x[None, :], t, [1.004, 0.001], 0.01, 0.01, FS)
    assert st.shape == (2, 1, tr.size) and st[0, 0, tr.size // 2] == -5 and np.isnan(st[1]).all()


def test_interpolate_bad_by_column_uses_same_column():
    col = np.arange(6) % 2
    rows = np.array([0.0, 10, 2, 10, 4, 10])[:, None]
    out = lam.interpolate_bad_by_column(rows, col, [2])
    assert out[2, 0] == pytest.approx(2.0)                   # from rows 0 and 4, not the 10s next door


def test_locate_layers_weighted_median_and_layers():
    depth = np.arange(32) * 25.0
    loc = lam.locate_layers(depth, {"a": 600.0, "b": 650.0, "c": 700.0, "d": None}, weights={"b": 3.0})
    assert loc["pyramidale_um"] == 650.0 and loc["spread_um"] == 100.0
    assert 650.0 in loc["layers"]["pyramidale"] and 700.0 in loc["layers"]["radiatum"]


def test_threshold_crossings_counts_spikes():
    rng = np.random.default_rng(1)
    hp = rng.normal(0, 1, (2, 30000)); hp[0, [1000, 5000, 9000]] = -20
    mad = lam.noise_mad(hp)
    n = lam.threshold_crossings(hp, mad, 6).sum(1)
    assert n[0] == 3 and n[1] == 0


def test_fastica_recovers_laminar_generators():
    rng = np.random.default_rng(0)
    T = 30000
    depth = np.arange(24) * 25.0
    maps = np.stack([np.exp(-((depth - 450) / 60) ** 2),          # a local generator
                     np.clip((depth - 300) / 275, 0, 1),            # a ramp (sharp-wave-like)
                     np.ones_like(depth)], 1)                      # volume conduction / reference
    S = np.vstack([rng.laplace(size=T), np.sign(np.sin(np.arange(T) / 50.0)) * rng.random(T), rng.standard_t(3, T)])
    X = maps @ S + 0.01 * rng.normal(size=(24, T))
    r = lam.fastica(X, 3)
    assert r["mixing"].shape == (24, 3) and r["explained"] > 0.99
    c = np.abs(np.corrcoef(np.vstack([r["sources"], S]))[:3, 3:])
    assert np.all(c.max(1) > 0.98)
    assert np.allclose(r["mixing"] @ r["sources"], X - r["mean"][:, None], atol=0.05)
    assert np.allclose(np.abs(r["mixing"]).max(0), 1.0)
