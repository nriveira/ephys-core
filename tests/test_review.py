"""ephys_core.review: snippets and the hand-verification page (synthetic data only)."""
import base64
import json

import numpy as np
import pytest

from ephys_core.review import Panel, read_labels, snippets, write_review


def test_snippets_shape_alignment_and_edges():
    fs = 1000.0
    t = np.arange(0, 2, 1 / fs) + 10.0
    X = np.vstack([np.arange(t.size, dtype=float), -np.arange(t.size, dtype=float)])
    t_ms, S = snippets(t, X, [10.5, 10.001, 11.999], pre_s=0.01, post_s=0.01, fs=fs)
    assert S.shape == (3, 2, 21) and t_ms[0] == pytest.approx(-10) and t_ms[10] == 0
    assert S[0, 0, 10] == 500 and S[0, 1, 10] == -500
    assert np.isnan(S[1, 0, :9]).all() and S[1, 0, 9] == 0          # before the recording -> NaN
    assert np.isnan(S[2, 0, -10:]).all()


def test_panel_checks_shape():
    with pytest.raises(ValueError):
        Panel("x", np.arange(5), np.zeros((2, 1, 4)), ["a"])
    with pytest.raises(ValueError):
        Panel("x", np.arange(5), np.zeros((2, 1, 5)), ["a"], kind="nope")


def test_write_review_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    t_ms = np.linspace(-50, 50, 101)
    data = rng.normal(size=(3, 2, 101)) * [[[1.0], [1000.0]]]
    data[1, 0, 5] = np.nan
    events = [{"t": 1.0 + i, "start": 0.99 + i, "end": 1.01 + i, "score": np.float32(i), "ok": np.bool_(i % 2)} for i in range(3)]
    page = write_review(tmp_path / "rev", events, [Panel("p", t_ms, data, ["a", "b"])], title="T", key="k1")
    assert page.exists() and "data.js" in page.read_text()
    js = (tmp_path / "rev" / "data.js").read_text()
    payload = json.loads(js[len("window.REVIEW = "):].rstrip().rstrip(";"))
    assert payload["key"] == "k1" and [e["id"] for e in payload["events"]] == [0, 1, 2]
    p = payload["panels"][0]
    q = np.frombuffer(base64.b64decode(p["b64"]), "<i2").reshape(3, 2, 101).astype(float)
    back = np.where(q == -32768, np.nan, q * np.array(p["scale"])[..., None])
    ok = np.isfinite(data)
    assert np.isnan(back[1, 0, 5])
    tr_max = np.nanmax(np.abs(data), axis=2, keepdims=True)
    err = np.where(ok, np.abs(back - data), 0.0) / tr_max
    assert err.max() < 1e-4                      # one scale per trace: the 1 µV trace survives beside the 1000 µV one


def test_write_review_rejects_mismatched_panel(tmp_path):
    with pytest.raises(ValueError):
        write_review(tmp_path, [{"t": 0.0}], [Panel("p", np.arange(3), np.zeros((2, 1, 3)), ["a"])], title="T")


def test_read_labels(tmp_path):
    f = tmp_path / "l.csv"
    f.write_text("id,t,label\n0,1.0,yes\n1,2.0,\n2,3.0,no\n")
    assert read_labels(f) == {0: "yes", 2: "no"}


def test_blind_page_drops_fields(tmp_path):
    from ephys_core.review import write_review as wr
    ev = [{"t": 1.0, "start": 0.9, "end": 1.1, "source": "online", "score": 3.0, "state": "still"}]
    wr(tmp_path, ev, [Panel("p", np.arange(3), np.zeros((1, 1, 3)), ["a"])], title="T", rater=True,
       fields=["state"], shade=False)
    js = (tmp_path / "data.js").read_text()
    payload = json.loads(js[len("window.REVIEW = "):].rstrip().rstrip(";"))
    assert payload["events"] == [{"t": 1.0, "state": "still", "id": 0}] and payload["rater"] and not payload["shade"]
    assert "online" not in js


def test_kappas_and_agreement(tmp_path):
    from ephys_core.review import agreement, cohen_kappa, fleiss_kappa, read_ratings
    assert cohen_kappa(list("yyyn"), list("yyyn")) == 1.0
    assert cohen_kappa(list("yn"), list("ny")) == pytest.approx(-1.0)
    # Fleiss' 1971 style check: perfect agreement -> 1
    assert fleiss_kappa([["y", "y", "y"], ["n", "n", "n"]]) == 1.0
    (tmp_path / "a.csv").write_text("id,rater,label\n0,nick,yes\n1,nick,no\n2,nick,yes\n3,nick,unsure\n")
    (tmp_path / "b.csv").write_text("id,label\n0,yes\n1,yes\n2,yes\n")
    r = read_ratings([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert set(r) == {"nick", "b"} and r["b"] == {0: "yes", 1: "yes", 2: "yes"}
    ag = agreement(r, reference="nick")
    assert ag["pairwise"][0]["n"] == 3 and ag["pairwise"][0]["agree"] == pytest.approx(2 / 3)
    assert [d["id"] for d in ag["disagreements"]] == [1]
    assert ag["n_items"] == 4 and ag["n_all_rated"] == 3


def test_mean_power_bounds_finds_burst_edges():
    from ephys_core.swr import mean_power_bounds
    fs = 1250.0
    t = np.arange(0, 4, 1 / fs)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, t.size) * 0.2
    burst = (t > 2.0) & (t < 2.05)
    x = x + np.where(burst, 10 * np.sin(2 * np.pi * 180 * t) * np.hanning(burst.sum()).repeat(1)[np.cumsum(burst) - 1], 0)
    from ephys_core.swr import ripple_band
    band = ripple_band(x, fs, 120, 250)
    (e,) = mean_power_bounds(band, t, [(1.9, 2.15)], fs=fs)
    assert 2.0 < e["peak"] < 2.05 and e["peak_power_ratio"] > 50
    assert 1.95 < e["start"] < 2.015 and 2.035 < e["end"] < 2.1 and e["duration"] == pytest.approx(e["end"] - e["start"])
    (q,) = mean_power_bounds(band, t, [(0.5, 0.6)], fs=fs, reference=1e9)    # never above: no bounds
    assert q["start"] is None and q["end"] is None


def test_ekl_detect_finds_a_burst():
    pytest.importorskip("ripple_detection")
    from ephys_core.ekl import ekl_detect
    fs = 1500.0
    t = np.arange(0, 20, 1 / fs)
    rng = np.random.default_rng(2)
    X = rng.normal(0, 1, (3, t.size))
    m = (t > 10.0) & (t < 10.06)
    X[:, m] += 8 * np.sin(2 * np.pi * 190 * t[m])
    for meth in ("Kay", "Karlsson"):
        ev = ekl_detect(t, X, fs, meth)
        assert any(e["start"] < 10.03 < e["end"] for e in ev), meth
    sp = np.where(t > 9, 20.0, 0.0)                  # running during the burst: gated out
    assert not any(e["start"] < 10.03 < e["end"] for e in ekl_detect(t, X, fs, "Kay", speed=sp))
