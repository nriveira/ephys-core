"""swr_screen: per-channel ripple screen on synthetic channels, no probe map."""
from __future__ import annotations

import csv

import numpy as np
import pytest

from ephys_core import io as dio
from ephys_core import swr_screen as scr


def _session(duration=180.0, fs=3000.0, seed=1):
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    noise = lambda: 15.0 * rng.standard_normal(n)
    times = np.arange(2.0, duration - 2.0, 2.5) + rng.uniform(-0.3, 0.3, size=int((duration - 4.0) / 2.5) + 1)[:len(np.arange(2.0, duration - 2.0, 2.5))]
    ripple = np.zeros(n)
    sw = np.zeros(n)
    burst = np.zeros(n)
    for c in times:
        w = slice(int((c - 0.15) * fs), int((c + 0.15) * fs))
        tt = t[w] - c
        ripple[w] += 60.0 * np.exp(-tt ** 2 / (2 * 0.012 ** 2)) * np.sin(2 * np.pi * 165.0 * tt)
        sw[w] += -250.0 * np.exp(-tt ** 2 / (2 * 0.025 ** 2))
    for c in times + 1.2:                     # broadband bursts on the "emg" channel, between ripples
        a = int((c - 0.025) * fs)
        burst[a:a + int(0.05 * fs)] += 150.0 * rng.standard_normal(int(0.05 * fs))
    data = np.column_stack([noise() + ripple + sw, noise() + ripple, noise() + burst, noise()])
    names = ["E1", "E2", "E3", "E4"]
    return dio.TimeSeries(t, data, names, fs, source="synthetic", units=["uV"] * 4), times


@pytest.fixture(scope="module")
def result():
    ts, times = _session()
    return scr.screen(ts), times


def test_ripple_channel_with_sharp_wave_is_likely_and_first(result):
    res, times = result
    by = {c.name: c for c in res.channels}
    s = by["E1"].summary
    assert s["verdict"] == "likely"
    assert res.ranked()[0].name == "E1"
    assert abs(s["n_kept"] - len(times)) <= 3
    assert 145 <= s["freq_hz"] <= 185
    assert s["sw_frac"] > 0.9 and s["sw_polarity"] == "-" and s["sw_uV"] < -100
    peaks = np.array([e["peak"] for e in by["E1"].events])
    assert np.all(np.min(np.abs(peaks[:, None] - times[None, :]), axis=1) < 0.02)


def test_ripples_without_sharp_wave_are_not_likely(result):
    res, _ = result
    s = {c.name: c for c in res.channels}["E2"].summary
    assert s["n_kept"] > 20 and s["verdict"] != "likely"


def test_broadband_bursts_are_vetoed_and_noise_is_not_likely(result):
    res, _ = result
    by = {c.name: c for c in res.channels}
    assert by["E3"].summary["rejected"].get("broadband", 0) >= 30
    assert by["E3"].summary["verdict"] != "likely"
    assert by["E4"].summary["verdict"] in ("unlikely", "no events")


def test_optional_vetoes_report_what_ran(result):
    res, _ = result
    assert res.vetoes["movement"] == "no aux channels" and res.vetoes["reference"] == "off"
    assert any("movement veto" in n for n in res.notes)


def test_shared_events_and_global_veto():
    ts, _ = _session(duration=60.0)
    res = scr.screen(ts, global_frac=0.3)
    e1 = {c.name: c for c in res.channels}["E1"]
    # E1's ripples are also on E2: one of three other channels
    assert e1.summary["rejected"].get("global", 0) >= 10


def test_reference_channel_veto():
    ts, _ = _session(duration=60.0)
    res = scr.screen(ts, channels=["E1", "E3"], noise_channel="E2")
    assert {c.name: c for c in res.channels}["E1"].summary["rejected"].get("reference", 0) >= 10
    with pytest.raises(ValueError):
        scr.screen(ts, noise_channel="nope")


def test_tables_and_report(result, tmp_path):
    res, _ = result
    paths = scr.write_tables(res, tmp_path)
    rows = list(csv.DictReader(open(paths["channels"])))
    assert [r["channel"] for r in rows][0] == "E1" and len(rows) == 4
    assert "E1" in scr.format_table(res)
    pytest.importorskip("matplotlib")
    page = scr.write_report(res, tmp_path / "rep")
    assert page.exists() and "E1" in page.read_text()


def test_cli_on_npy(tmp_path):
    ts, _ = _session(duration=40.0)
    f = tmp_path / "rec.npy"
    np.save(f, np.asarray(ts.data, dtype=np.float32))
    assert scr.main([str(f), "--fs", "3000", "--out", str(tmp_path / "out"), "--no-report"]) == 0
    assert (tmp_path / "out" / "channels.csv").exists()


def test_large_low_frequency_transients_are_flagged():
    """Sharp mV transients ring at the band's low edge and look like a sharp wave; they must not count."""
    fs, duration = 3000.0, 120.0
    rng = np.random.default_rng(3)
    n = int(duration * fs)
    t = np.arange(n) / fs
    y = 15.0 * rng.standard_normal(n)
    for c in np.arange(2.0, duration - 2.0, 3.0):
        tt = t - c
        y += 4000.0 * np.exp(-np.abs(tt) / 0.004)          # a 4 mV spike: broadband, mostly low frequency
    ts = dio.TimeSeries(t, np.column_stack([y]), ["X"], fs, source="synthetic", units=["uV"])
    s = scr.screen(ts, narrow_min=0).channels[0].summary
    assert s["n_kept"] >= 10
    assert s["flags"] and s["verdict"] == "unlikely"


def test_review_pages_hold_single_events_not_averages(result, tmp_path):
    import json
    res, _ = result
    idx = scr.write_review_pages(res, tmp_path)
    assert "E1/index.html" in idx.read_text()
    js = (tmp_path / "review" / "E1" / "data.js").read_text()
    data = json.loads(js[js.index("{"):js.rindex("}") + 1])
    e1 = {c.name: c for c in res.channels}["E1"]
    assert len(data["events"]) == len(e1.events) + len(e1.rejected)
    assert [p["title"].split()[0] for p in data["panels"]] == ["E1", "ripple", "2–40", "normalised"]
    assert all(p["n_tr"] == 1 for p in data["panels"])          # one channel, no laminar stack
    assert data["events"][0]["status"] == "kept"
    assert "average" not in json.dumps(res.to_dict()["channels"][0])
