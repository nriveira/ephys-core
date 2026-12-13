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
