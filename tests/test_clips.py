"""Clips: raw samples come out untouched, layers match the viewer, files read back, and the server round trip."""
import csv
import io
import json
import time

import numpy as np
import pytest
from scipy.io import loadmat

import core_checks as cc
from ephys_core import analysis, clips
from ephys_core import io as dio
from ephys_core.viewer import server

LABELS = """# exported labels
t,start,end,hb_start,hb_end,hb_peak,id,label
10.0,9.98,10.02,9.9,10.1,10.01,1,yes
25.0,,,24.95,25.04,25.001,2,yes
40.0,39.9,40.1,,,,3,no
"""


@pytest.fixture
def rec(tmp_path):
    fs, t = 1000.0, np.arange(0, 60, 1e-3)
    data = (1000 * np.c_[np.sin(2 * np.pi * 8 * t), np.sin(2 * np.pi * 150 * t), np.cos(2 * np.pi * 8 * t)]).astype(np.int16)
    (tmp_path / "rec").mkdir()
    return dio.TimeSeries(t + 90.0, data, ["CH1", "CH2", "CH3"], fs, str(tmp_path / "rec"), scale=np.full(3, 0.195), units=["uV"] * 3,
                          events={"TTL3 on": np.array([95.0, 99.0])})


def test_raw_is_the_recorded_samples_and_layers_match_the_viewer(rec):
    layer = {"analysis": "filtered", "channels": "CH2", "params": {"low_hz": 100, "high_hz": 200}}
    c, = clips.extract(rec, {"clips": [{"t0": 94.5, "t1": 95.5}], "channels": "CH3,CH1", "layers": [layer], "events": ["TTL3 on"]})
    i = slice(4500, 5500)
    assert c.channels == ["CH3", "CH1"] and c.fs == 1000.0 and np.array_equal(c.t, rec.t[i])
    assert np.array_equal(c.raw, (rec.data[i][:, [2, 0]] * 0.195).astype(np.float32))
    y = c.layers[0]["traces"][0].y
    assert y.size == c.t.size and np.allclose(y, rec.channel("CH2")[i], atol=2.0)      # no filter edge at the cut
    assert [(e["set"], e["start"]) for e in c.events] == [("TTL3 on", 95.0)]


def test_spectrum_describes_the_clip_alone():
    t = np.arange(0, 20, 1e-3)
    y = np.where((t >= 9) & (t <= 11), np.sin(2 * np.pi * 50 * t), 50 * np.sin(2 * np.pi * 200 * t))
    ts = dio.TimeSeries(t, y, ["CH1"], 1000.0, units=["uV"])
    c, = clips.extract(ts, {"clips": [{"t0": 9, "t1": 11}], "layers": [{"analysis": "psd", "params": {"nperseg": 500}}]})
    tr = c.layers[0]["traces"][0]
    assert abs(tr.x[np.argmax(tr.y)] - 50) < 3


def test_resampling_removes_what_would_alias(rec):
    c, = clips.extract(rec, {"clips": [{"t0": 100, "t1": 102}], "resample_hz": 200, "channels": "CH1,CH2"})
    assert c.fs == 200.0 and np.allclose(np.diff(c.t), 0.005)
    assert np.ptp(c.raw[:, 1]) < 5 and np.ptp(c.raw[:, 0]) > 380       # 150 Hz is above the new Nyquist, 8 Hz is kept


def test_dropped_samples_are_reported_and_bad_channels_left_out(rec):
    rec.t = np.r_[rec.t[:5000], rec.t[5000:] + 0.1]
    recipe = {"clips": [{"t0": 94.9, "t1": 95.3}]}
    c, = clips.extract(rec, recipe, layout={"contacts": [], "bad": ["CH2"]})
    assert c.channels == ["CH1", "CH3"] and c.left_out == ["CH2"] and len(c.gaps) == 1 and abs(c.gaps[0][0] - 94.999) < 1e-9
    named, = clips.extract(rec, {**recipe, "channels": "CH2"}, layout={"contacts": [], "bad": ["CH2"]})
    assert named.channels == ["CH2"]
    assert clips.render([c], fmt="png", dpi=50)[:4] == b"\x89PNG"


def test_files_read_back_and_the_recipe_runs_again(rec, tmp_path):
    ev = [{"start": 94.98, "end": 95.03, "peak": 95.0}]
    recipe = {"clips": clips.around(ev, 100, 50, name="ripple"), "marks": {"mine": ev},
              "layers": [{"analysis": "band_envelope", "channels": "CH2"}, {"analysis": "spectrogram", "channels": "CH1", "params": {"win_s": 0.05}},
                         {"analysis": "filtered", "channels": "CH1", "place": "overlay"}]}
    out = clips.export(rec, recipe, "fig 1", tmp_path, ("npz", "mat", "csv", "svg", "pdf"))
    d = tmp_path / "fig_1"
    assert out["dir"] == str(d) and sorted(p.name for p in d.iterdir()) == sorted(out["files"])
    z, m = np.load(d / "ripple_95.000.npz"), loadmat(d / "ripple_95.000.mat")
    assert z["raw"].shape == (150, 3) and float(z["zero"]) == 95.0 and list(z["events_set"]) == ["mine"]
    assert np.array_equal(m["raw"], z["raw"]) and [str(x[0]) for x in m["channels"].ravel()] == ["CH1", "CH2", "CH3"]
    assert z["layer1_y"].shape == (150, 2) and z["layer2_map_z"].shape == (z["layer2_map_f"].size, z["layer2_map_t"].size)
    rows = list(csv.reader(open(d / "ripple_95.000_raw.csv")))
    assert rows[0] == ["time_s", "rel_s", "CH1 (uV)", "CH2 (uV)", "CH3 (uV)"] and len(rows) == 151
    assert np.allclose(np.array(rows[1:], float)[:, 2:], z["raw"], rtol=1e-6) and abs(float(rows[1][1]) + 0.1) < 1e-6
    assert "<text" in (d / "figure.svg").read_text()                      # editable text, not outlines
    again = clips.export(rec, json.loads((d / "clips.json").read_text()), "fig 1", tmp_path, ("npz",))
    assert again["dir"].endswith("fig_1_2")                               # an earlier export is never overwritten
    assert np.array_equal(np.load(tmp_path / "fig_1_2" / "ripple_95.000.npz")["raw"], z["raw"])


def test_label_csv_uses_confirmed_rows_and_one_extent_per_event():
    ev = clips.read_events(io.StringIO(LABELS))
    assert [(e["start"], e["end"], e["peak"]) for e in ev] == [(9.98, 10.02, 10.01), (24.95, 25.04, 25.001)]
    assert len(clips.read_events(io.StringIO(LABELS), label=None)) == 3
    with pytest.raises(ValueError, match="time column"):
        clips.read_events(io.StringIO("a,b\n1,2\n"))


def test_recipes_are_checked(rec):
    norm = lambda **k: clips.normalise(rec, k)
    assert norm(clips=[{"t0": 80, "t1": 91}])["clips"][0]["t0"] == 90.0
    assert [c["file"] for c in norm(clips=[{"name": "A 1", "t0": 91, "t1": 92}, {"name": "a_1", "t0": 91, "t1": 92}])["clips"]] == ["A_1", "a_1_2"]
    for bad in ({"clips": [{"t0": 1, "t1": 2}]}, {"clips": [{"t0": float("nan"), "t1": 92}]}, {"colour": 1}, {"figure": {"dpi": 3}}):
        with pytest.raises(ValueError):
            clips.normalise(rec, bad)
    with pytest.raises(KeyError):
        norm(channels="CH9")


def test_another_stream_comes_on_the_same_clock(tmp_path):
    cc.make_fake_glance(tmp_path)
    ts = dio.load(tmp_path)
    other = next(s for s in ts.recording_meta["stream_channels"] if s != ts.stream)
    a = float(ts.t[0]) + 1
    c, = clips.extract(ts, {"clips": [{"t0": a, "t1": a + 1}], "streams": [{"stream": other}]})
    s = c.streams[0]
    ref = dio.load(ts.source, stream=other)
    k = (ref.t >= a - 0.4 / ref.fs) & (ref.t < a + 1 - 0.4 / ref.fs)
    assert k.any() and np.array_equal(s["t"], ref.t[k]) and np.allclose(s["data"][:, 0], ref.channel(0)[k])
    assert clips.render([c], fmt="svg")


def test_server_saves_previews_and_exports_clips(rec):
    srv = server.serve_in_background(rec, port=0)
    try:
        url = srv.url + "/api/clips"
        st = cc.http_get(url)
        assert st["recipe"]["clips"] == [] and st["can_draw"]
        r = cc.http_post(url + "/around", {"csv": LABELS.replace("10.0,9.98,10.02,9.9,10.1,10.01", "95.0,94.9,95.1,,,"), "name": "swr"})
        assert len(r["clips"]) == 1 and r["outside"] == 1                 # the event at 25 s is before this recording starts
        body = {"recording": st["recording"], "recipe": {**st["recipe"], "clips": r["clips"], "marks": r["marks"]}}
        cc.http_post(url, body)
        assert cc.http_get(url)["recipe"]["clips"][0]["name"] == "swr 95.000"
        assert cc.http_post(url + "/preview", body)["clips"] == 1
        cc.http_post(url + "/export", {**body, "name": "x", "formats": ["npz"]})
        for _ in range(100):
            job = cc.http_get(srv.url + "/api/jobs")["jobs"][0]
            if job["status"] != "running":
                break
            time.sleep(0.05)
        assert job["status"] == "done", job
        assert (clips.clips_dir(rec) / "x" / "swr_95.000.npz").exists()
        with pytest.raises(Exception):
            cc.http_post(url, {**body, "recording": "elsewhere|"})
    finally:
        srv.shutdown()


def test_saved_clips_survive_a_missing_analysis(rec):
    r = clips.save(rec, {"clips": [{"t0": 91, "t1": 92}], "layers": [{"analysis": "psd"}]})
    fn = analysis.REGISTRY.pop("psd")
    try:
        assert clips.load(rec)["clips"] == r["clips"] and clips.load(rec)["layers"] == []
    finally:
        analysis.REGISTRY["psd"] = fn


def test_periods_of_one_length_have_the_same_samples_and_layers_follow():
    fs = 30000.0
    t = 27.3004 + np.arange(int(fs * 8)) / fs
    ts = dio.TimeSeries(t, np.random.default_rng(0).normal(size=(t.size, 1)), ["CH1"], fs, units=["uV"])
    ev = [{"start": p, "end": p, "peak": p} for p in (28.973217, 30.0388, 31.0204, 32.848377, 33.9492)]
    out = clips.extract(ts, {"clips": clips.around(ev), "layers": [{"analysis": "filtered"}]})
    assert {c.t.size for c in out} == {6000} and all(np.array_equal(c.layers[0]["traces"][0].x, c.t) for c in out)
    end, = clips.extract(ts, {"clips": [{"t0": 35, "t1": 99}]})
    assert end.t[-1] == t[-1]


def test_an_extent_that_only_touches_the_clip_is_not_in_it():
    e = lambda a, b: {"start": a, "end": b, "peak": a}
    assert [x["start"] for x in clips._within([e(1, 2), e(1, 2.1), e(2, 2), e(3, 4)], "s", 2, 3)] == [1, 2]


def test_bad_channels_in_the_recipe_are_interpolated_in_the_csd():
    ts, layout, *_ = cc.make_laminar(dur=12.0)
    ts.data = ts.data.copy()
    ts.data[:, 8] *= 40                                                    # one broken contact swamps the second derivative
    recipe = {"clips": [{"t0": 9.9, "t1": 10.1}], "layers": [{"analysis": "csd_map"}]}
    top = lambda r: np.percentile(np.abs(clips.extract(ts, r, layout=layout)[0].layers[0]["traces"][0].z), 99)
    c, = clips.extract(ts, {**recipe, "bad": ["CH9"]}, layout=layout)
    assert "CH9" not in c.channels and c.bad == ["CH9"] and layout["bad"] == []
    assert top({**recipe, "bad": ["CH9"]}) < 0.2 * top(recipe)


def test_legend_names_are_short_but_distinct():
    b, l = "Ripple Detector BroadbandStream-B TTL8 on (Record Node 121)", "Ripple Detector LFPStream-B TTL8 on (Record Node 121)"
    assert clips._short_names([b, "TTL3 on"], {"TTL3 on": "LED"}) == {b: "Ripple Detector TTL8 on", "TTL3 on": "LED"}
    assert clips._short_names([b, l], None) == {b: b, l: l}


@pytest.fixture
def ripples(tmp_path):
    """Quiet noise with a strong and a weak 170 Hz burst."""
    fs, t = 2500.0, 20 + np.arange(0, 60, 1 / 2500.0)
    y = np.random.default_rng(1).normal(size=t.size) * 15
    for p, a in ((30.0, 120.0), (55.0, 14.0)):
        y += a * np.exp(-((t - p) / 0.012) ** 2) * np.sin(2 * np.pi * 170 * (t - p))
    (tmp_path / "rec").mkdir()
    return dio.TimeSeries(t, y[:, None], ["CH1"], fs, str(tmp_path / "rec"), units=["uV"])


BAND = {"analysis": "filtered", "channels": "CH1", "params": {"low_hz": 120, "high_hz": 200, "order": 3}}


def test_nss_curve_is_the_detectors_and_its_crossings_are_the_event(ripples):
    from ephys_core import detect
    clip = {"clips": [{"t0": 29.9, "t1": 30.1, "zero": 30.0}], "layers": [BAND]}
    la = clips.extract(ripples, clip)[0].layers[0]
    det = detect.run(ripples, "swr_nss", "CH1", {})
    ev = next(e for e in det["events"] if abs(e["peak"] - 30) < 0.02)
    nss = next(tr for tr in la["traces"] if tr.name == "CH1 NSS (SD)")
    assert abs(nss.y.max() - ev["score"]) < 1e-9                           # the whole recording's mean and SD, not the clip's
    x = {tr.name: tr.x for tr in la["traces"] if tr.kind == "events"}
    up, down = x["CH1 NSS rises through 2 SD"], x["CH1 NSS falls through 2 SD"]
    assert up.size == down.size == 1 and 0 <= ev["start"] - up[0] <= 1 / 1250 and 0 <= down[0] - ev["end"] <= 1 / 1250
    assert up[0] < x["CH1 NSS rises through 5 SD"][0] < 30 < x["CH1 NSS falls through 5 SD"][-1] < down[0]


def test_envelope_crossings_are_where_the_power_is_the_sessions_mean(ripples):
    from ephys_core import swr
    ev = [{"start": 29.98, "end": 30.02, "peak": 30.0}]
    la = clips.extract(ripples, {"clips": clips.around(ev), "marks": {"r": ev}, "layers": [BAND]})[0].layers[0]
    _, filt, _, _ = swr.nss_signal(ripples, "CH1", 120, 200, 3, 8.8)
    env = analysis.envelope(filt, 1250.0)
    level = la["detect"]["envelope_level"]
    assert abs(level - np.sqrt(np.mean(env ** 2))) < 1e-9
    a, b = (next(tr.x for tr in la["traces"] if tr.name == f"CH1 Hilbert envelope {w} through mean power") for w in ("rises", "falls"))
    tr = next(tr for tr in la["traces"] if tr.name.startswith("CH1 Hilbert envelope (uV)"))
    assert a.size == b.size == 1 and a[0] < 30 < b[0]
    assert np.allclose(np.interp([a[0], b[0]], tr.x, tr.y), level) and tr.y[(tr.x > a[0]) & (tr.x < b[0])].min() > level


def test_a_ripple_below_the_high_threshold_has_no_nss_crossings(ripples):
    la = clips.extract(ripples, {"clips": [{"t0": 54.9, "t1": 55.1}], "layers": [{**BAND, "detect": {"high_sd": 50, "low_sd": 40}}]})[0].layers[0]
    assert all(tr.x.size == 0 for tr in la["traces"] if "NSS" in tr.name and tr.kind == "events")


def test_curves_are_on_by_default_only_in_the_ripple_band(ripples):
    names = lambda **k: [tr.name for tr in clips.extract(ripples, {"clips": [{"t0": 29.9, "t1": 30.1}], "layers": [{**BAND, **k}]})[0].layers[0]["traces"]]
    theta = {"low_hz": 5, "high_hz": 12}
    assert len(names()) > 1 and len(names(detect=False)) == len(names(params=theta)) == len(names(place="overlay")) == 1
    assert len(names(params=theta, detect=True)) > 1
    for bad in ({"high_sd": 1}, {"sd": 3}, 5):
        with pytest.raises(ValueError):
            names(detect=bad)


def test_curves_are_drawn_exported_and_recorded(ripples, tmp_path):
    recipe = {"clips": [{"name": "a", "t0": 29.9, "t1": 30.1}, {"name": "b", "t0": 54.9, "t1": 55.1}], "layers": [BAND]}
    d = tmp_path / "x"
    clips.export(ripples, recipe, "x", tmp_path, ("npz", "csv", "svg"))
    z = np.load(d / "a.npz")
    assert list(z["layer1_2_names"]) == ["CH1 NSS (SD)", "CH1 Hilbert envelope (uV)"] and z["layer1_y"].shape[1] == 1
    assert "layer1 CH1 NSS rises through 5 SD" in list(z["events_set"])
    svg = (d / "figure.svg").read_text()
    assert all(s in svg for s in (">NSS<", ">Hilbert envelope<", ">mean power<", ">2 and 5 SD<"))
    saved = json.loads((d / "clips.json").read_text())["layers"][0]["detect"]
    assert saved["high_sd"] == 5 and saved["nss_sd"] > 0 and saved["mean_power"] > 0
    assert clips.render(clips.extract(ripples, {**recipe, "figure": {"scale_bars": False}}), {"scale_bars": False}, "png", 60)
