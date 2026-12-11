"""Tests for the modules ephys-core adds on top of DataAnalyzer: paths, report, signal, probe.depth_layout."""
from __future__ import annotations

import numpy as np
import pytest

from ephys_core import io as dio
from ephys_core import paths, probe, signal
from ephys_core.report import Report


# ---------------------------------------------------------------- paths

@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv(paths.ENV_ROOT, raising=False)
    monkeypatch.setenv(paths.ENV_CONFIG, str(tmp_path / "cfg" / "paths.toml"))
    return tmp_path


def test_env_var_wins_over_config(clean_env, monkeypatch):
    a, b = clean_env / "a", clean_env / "b"
    a.mkdir(); b.mkdir()
    paths.write_config(b)
    assert paths.data_root() == b
    monkeypatch.setenv(paths.ENV_ROOT, str(a))
    assert paths.data_root() == a


def test_relative_names_resolve_under_root(clean_env):
    root = clean_env / "data"
    (root / "U1" / "sess").mkdir(parents=True)
    paths.write_config(root)
    assert paths.data("U1/sess") == root / "U1" / "sess"
    assert paths.relative(root / "U1" / "sess") == paths.Path("U1/sess")
    with pytest.raises(FileNotFoundError):
        paths.data("U1/missing")
    assert paths.data("U1/missing", must_exist=False) == root / "U1" / "missing"


def test_unconfigured_root_explains_how_to_set_it(clean_env):
    with pytest.raises(paths.DataRootNotFound, match="ephys-paths --init"):
        paths.data_root()
    assert not paths.is_available()


def test_unmounted_drive_says_so(clean_env, monkeypatch):
    monkeypatch.setenv(paths.ENV_ROOT, "/Volumes/NoSuchDrive_ephys_test/RippleDetection")
    with pytest.raises(paths.DataRootNotFound, match="not mounted"):
        paths.data_root()
    # check=False still returns the configured path (for writing configs offline)
    assert str(paths.data_root(check=False)).endswith("RippleDetection")


def test_write_config_keeps_other_keys(clean_env):
    cfg = paths.config_file()
    cfg.parent.mkdir(parents=True)
    cfg.write_text('data_root = "/old"\noutput = "/out"\n')
    paths.write_config("/new")
    d = paths.read_config()
    assert d == {"data_root": "/new", "output": "/out"}


def test_cli_reports_status(clean_env, capsys):
    root = clean_env / "data"
    root.mkdir()
    assert paths.main(["--init", str(root)]) == 0
    assert "reachable" in capsys.readouterr().out


# ---------------------------------------------------------------- report

def test_report_writes_page_with_figures_tables_and_params(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib
    matplotlib.use("Agg")
    rep = Report("where_am_i · test", tmp_path / "run", params={"channel": "A_CH22", "_path": "hidden"},
                 formats=("png", "svg"))
    rep.section("Profiles", "Depth profiles of three landmarks.")
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    p = rep.figure(fig, "csd", caption="ripple CSD")
    fig2, _ = plt.subplots()
    rep.figure(fig2, "csd")                                    # same name: does not overwrite
    rep.table([{"layer": "pyr", "z_um": 525.0}, {"layer": "slm", "z_um": 150.0, "note": "<b>"}], caption="layers")
    rep.text("one\n\ntwo")
    out = rep.write()
    page = out.read_text()
    assert p.name == "csd.png" and (tmp_path / "run" / "csd.svg").exists() and (tmp_path / "run" / "csd_2.png").exists()
    assert 'src="csd.png"' in page and 'src="csd_2.png"' in page
    assert "ripple CSD" in page and "A_CH22" in page and "hidden" not in page
    assert "&lt;b&gt;" in page
    assert page.count('<figure class="fig"') == 2 and '<a href="#Profiles">' in page


def test_report_embed_makes_one_portable_file(tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    rep = Report("t", tmp_path, embed=True)
    rep.image("x.png", caption="c")
    page = rep.render()
    assert "data:image/png;base64," in page


def test_report_escapes_text(tmp_path):
    rep = Report("<script>alert(1)</script>", tmp_path)
    rep.text("<img onerror=x>")
    rep.table([{"a": "<i>"}])
    page = rep.render()
    assert "<script>alert(1)" not in page and "<img onerror" not in page and "<i>" not in page


# ---------------------------------------------------------------- signal

def test_ripple_band_removes_mains_harmonic():
    fs = 1250.0
    t = np.arange(0, 4, 1 / fs)
    x = np.sin(2 * np.pi * 180 * t) + np.sin(2 * np.pi * 200 * t)
    y = signal.ripple_band(x, fs)
    spec = np.abs(np.fft.rfft(y[500:-500]))
    f = np.fft.rfftfreq(y[500:-500].size, 1 / fs)
    p180 = spec[np.abs(f - 180) < 1].max()
    p200 = spec[np.abs(f - 200) < 1].max()
    assert p180 < 0.05 * p200


def test_bandpass_axis_matches_per_row():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3, 2000))
    Y = signal.bandpass(X, 1000.0, 5, 50, axis=1)
    assert np.allclose(Y[1], signal.bandpass(X[1], 1000.0, 5, 50))
    Z = signal.bandpass(X.T, 1000.0, 5, 50, axis=0)
    assert np.allclose(Z.T, Y)


def test_smooth_and_robust_z():
    assert np.allclose(signal.smooth(np.ones(50), 7), 1.0)
    z = signal.robust_z(np.r_[np.zeros(99), 100.0] + np.arange(100) * 1e-3)
    assert z[-1] > 50 and abs(np.median(z)) < 1e-9


def test_fill_gap_bridges_smoothly():
    t = np.linspace(0, 1, 1000)
    y = np.sin(2 * np.pi * 2 * t)
    bad = y.copy()
    bad[400:430] = 50.0
    Y = bad[:, None].copy()
    signal.fill_gap(Y, 400, 429, fit=20)
    assert np.max(np.abs(Y[:, 0] - y)) < 0.03           # cubic vs a sine over 30 samples


def test_decimate_session_matches_rate_and_blanks_artefact():
    fs, dur = 30000.0, 4.0
    t = np.arange(int(fs * dur)) / fs
    x = np.sin(2 * np.pi * 8 * t) * 100
    art = x.copy()
    art[(t > 2.0) & (t < 2.002)] += 5000
    ts = dio.TimeSeries(t, np.c_[x, art], names=["CH1", "CH2"], fs=fs, units=["uV", "uV"])
    td, X, fsd = signal.decimate_session(ts, target_hz=1250, chunk_s=1.0)
    assert fsd == 1250 and X.shape == (2, td.size) and abs(td.size - dur * 1250) <= 1
    assert np.max(np.abs(X[0] - np.sin(2 * np.pi * 8 * td) * 100)) < 1.0      # chunk seams invisible
    _, Xb, _ = signal.decimate_session(ts, ["CH2"], target_hz=1250, chunk_s=1.0, blank=np.array([[1.9995, 2.0025]]))
    assert np.max(np.abs(Xb[0] - X[0])) < 2.0                                   # artefact gone after blanking
    assert np.max(np.abs(X[1] - X[0])) > 50                                     # and there without it


def test_timeseries_index_of_and_ttl_line():
    ts = dio.synthetic(duration=2.0, fs=1000.0)
    assert ts.index_of(0.5) == 500 and list(ts.index_of([0.0, 1.999, 5.0])) == [0, 1999, 1999]
    ts.ttl = [dict(name="x", source="Ripple Detector", stream="S", line=1, on=np.r_[0.1], off=np.r_[0.2], node="")]
    assert ts.ttl_line("ripple", 1)["on"][0] == 0.1 and ts.ttl_line("ripple", 2) is None
    assert ts.processors == {}


# ---------------------------------------------------------------- probe.depth_layout

def test_depth_layout_sorts_poly2_shallow_to_deep():
    names = [f"A_CH{i}" for i in range(1, 33)]
    ts = dio.TimeSeries(np.arange(10) / 1000.0, np.zeros((10, 32)), names=names, fs=1000.0, units=["uV"] * 32)
    lay = probe.depth_layout(ts, "a1x32-poly2")
    assert len(lay) == 32 and np.all(np.diff(lay.z) < 0) and lay.z[-1] == 0.0
    # the deepest site (16) sits on RHD2132 amplifier 19 -> input 20
    assert lay.names[-1] == "A_CH20" and set(lay.col) == {0, 1}
    assert probe.depth_layout(ts).probe.startswith("A1x32-Poly2")          # auto: 32 headstage channels
