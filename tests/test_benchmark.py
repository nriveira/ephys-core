"""ephys_core.benchmark: detectors scored on hand labels and against each other, in Python and through the viewer."""
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import core_checks
from ephys_core import benchmark as B
from ephys_core import detect
from ephys_core import io as dio
from ephys_core.viewer import server

# ten candidates, 1 s apart and 40 ms long: yes at 1-4, no at 5-7, unsure at 8, blank at 9, online-only yes at 10
CSV = "id,t,start,end,hb_start,rater,label\n" + "".join(
    f"{i},{i}.02,{i}.0,{i}.04,{i}.005,,{lab}\n" for i, lab in enumerate(["yes"] * 4 + ["no"] * 3 + ["unsure", ""], 1)) + "10,10.02,,,,,yes\n"


def labels():
    return B.read_labels(io.StringIO(CSV))


def run(*events, name="a", **kw):
    ev = [dict(start=a, end=b, peak=(a + b) / 2, **({"score": s} if s is not None else {})) for a, b, s in events]
    return {"name": name, "label": name, "channel": "CH1", "params": {}, "events": ev, "t0": 0.0, "t1": 60.0, **kw}


def test_read_labels_windows_onsets_and_raters():
    lab = labels()
    assert lab.counts() == {"yes": 5, "no": 3, "unsure": 1, "unlabelled": 1}
    assert lab.onset[0] == pytest.approx(1.005) and np.isnan(lab.onset[-1])          # Hilbert start; none for the online-only one
    assert (lab.start[-1], lab.end[-1]) == (pytest.approx(9.995), pytest.approx(10.045))
    two = B.read_labels(io.StringIO("id,t,label,rater\n1,1,yes,x\n1,1,no,y\n2,2,yes,x\n2,2,yes,y\n"))
    assert list(two.label) == ["unsure", "yes"]
    for bad, why in (("a,b\n1,2\n", "label"), ("label\nyes\n", "time column"), ("t,label\n1,maybe\n", "unknown label"), ("", "empty")):
        with pytest.raises(ValueError, match=why):
            B.read_labels(io.StringIO(bad))


def test_score_counts_reviewed_and_unreviewed_separately():
    # two real, one false, one unsure, one on the blank candidate, two where nobody looked, two on the same ripple
    r = run((1.0, 1.05, 9), (1.03, 1.06, 5), (2.03, 2.1, 8), (5.0, 5.02, 7), (8.0, 8.1, 6), (9.0, 9.1, 5), (20, 20.1, 4), (30, 30.1, 3))
    s = B.score(r, labels(), 60.0)
    assert (s["tp"], s["fp"], s["fn"], s["on_unsure"]) == (2, 1, 3, 1)
    assert s["precision"] == pytest.approx(2 / 3) and s["recall"] == pytest.approx(2 / 5)
    assert (s["n_events"], s["n_reviewed"], s["n_confirmed"], s["n_unreviewed"]) == (8, 5, 3, 3)
    assert s["precision_floor"] == pytest.approx(2 / 6)
    assert s["latency_kind"] is None and s["latency_confirmed"] is None               # offline: no detection time
    lo, hi = s["precision_ci"]
    assert 0 <= lo < 2 / 3 < hi <= 1
    empty = B.score(run(), labels(), 60.0)
    assert empty["precision"] is None and empty["recall"] == 0 and empty["reviewed_share"] is None


def test_tolerance_widens_the_candidate():
    late = run((1.05, 1.06, 1))
    assert B.score(late, labels(), 60.0)["tp"] == 0
    assert B.score(late, labels(), 60.0, tol_ms=20)["tp"] == 1


def test_latency_recorded_and_simulated():
    pulses = run((1.015, 1.2, None), (1.03, 1.2, None), (2.035, 2.2, None), (5.025, 5.2, None), (10.01, 10.2, None), online=True)
    s = B.score(pulses, labels(), 60.0)
    assert s["latency_kind"] == "recorded"
    c, d = s["latency_confirmed"], s["latency_detected"]
    assert (c["n"], c["of"]) == (2, 3)                                                # candidate 10 has no measured start
    assert c["mean"] == pytest.approx(20.0) and c["sd"] == pytest.approx(np.sqrt(200))   # first pulse on each: 10 and 30 ms
    assert (d["n"], d["of"]) == (3, 4) and d["mean"] == pytest.approx(20.0)
    # a pulse counts at its rising edge: one that rose before the ripple and is still high does not find it
    assert B.score(run((0.9, 1.5, None), online=True), labels(), 60.0)["tp"] == 0
    causal = run((1.0, 1.05, 3))
    causal["events"][0]["detected"] = 1.025
    s = B.score(causal, labels(), 60.0)
    assert s["latency_kind"] == "simulated" and s["latency_confirmed"]["mean"] == pytest.approx(20.0)


def test_curve_and_common_rate():
    lab = labels()
    good = run((1.0, 1.04, 10), (2.0, 2.04, 9), (5.0, 5.04, 2), (20, 20.1, 1))
    c = B.curve(good, lab, 60.0)
    assert (c[0]["n_events"], c[0]["recall"], c[0]["precision"]) == (4, pytest.approx(0.4), pytest.approx(2 / 3))
    assert c[-1]["n_events"] == 1 and c[-1]["precision"] == 1.0
    at = B.at_rate(good, lab, 60.0, 2.0)
    assert at["n_events"] == 2 and at["precision"] == 1.0 and at["recall"] == pytest.approx(0.4)
    assert B.at_rate(good, lab, 60.0, 9.0) is None                                    # never fired that often
    assert B.curve(run((1, 1.1, 0), (2, 2.1, 0)), lab, 60.0) is None                  # no score to threshold
    out = B.benchmark({"good": good, "rare": run((3.0, 3.04, 5), (3.1, 3.2, 4), name="rare")}, lab, 600.0)
    assert out["rate"] == pytest.approx(0.2)                                          # all under MIN_RATE: the lowest
    out = B.benchmark({"good": good, "rare": run((3.0, 3.04, 5), (3.1, 3.2, 4), name="rare")}, lab, 60.0)
    assert out["rate"] == pytest.approx(2.0) and out["rows"][0]["at_rate"]["n_events"] == 2


def test_agreement_is_directional_and_sections_restrict():
    a, b = run((1, 1.1, 1), (2, 2.1, 2), (3, 3.1, 3), (4, 4.1, 4)), run((1.05, 1.2, 1), name="b")
    out = B.benchmark({"a": a, "b": b}, None, 60.0)
    assert out["agreement"] == [[1.0, 0.25], [1.0, 1.0]] and out["labels"] is None
    out = B.benchmark({"a": a, "b": b}, labels(), 60.0, sections=[[0.5, 2.5]])
    assert out["duration_s"] == 2.0 and out["rows"][0]["n_events"] == 2 and out["labels"]["yes"] == 2


def test_pool_uses_the_same_recordings_for_every_algorithm():
    a, b = run((1, 1.04, 5), (5, 5.04, 4)), run((2, 2.04, 5), name="b")
    recs = [{"key": "r1", "results": {"a": a, "b": b}, "labels": labels(), "t0": 0.0, "t1": 60.0},
            {"key": "r2", "results": {"a": a, "b": {**b, "params": {"z": 1}}}, "labels": labels(), "t0": 0.0, "t1": 60.0},
            {"key": "r3", "results": {"a": a}, "labels": labels(), "t0": 0.0, "t1": 60.0},
            {"key": "r4", "results": {"a": a, "b": b}, "labels": None, "t0": 0.0, "t1": 60.0}]
    out = B.pool(recs)
    assert out["recordings"] == ["r1", "r2"] and {s["key"]: s["why"] for s in out["skipped"]} == {"r3": "no run of b", "r4": "no hand labels"}
    ra, rb = out["rows"]
    assert (ra["tp"], ra["fp"], ra["fn"], ra["per_min"]) == (2, 2, 8, pytest.approx(2.0))
    assert rb["mixed_params"] and not ra["mixed_params"]
    c = [c for c in out["candidates"] if c["by"] == ["a"] and c["label"] == "yes"]
    assert [(x["recording"], round(x["start"], 6)) for x in c] == [(0, 1.0), (1, 1.0)]   # back on each recording's own clock
    assert B.pool(recs[2:])["rows"] == []
    assert len(B.to_csv(out).splitlines()) == 3


def test_make_result_from_an_outside_event_list(tmp_path):
    ts = dio.synthetic(duration=2.0)
    ts.source = str(tmp_path / "rec.npz")
    r = detect.make_result(ts, "my causal/one", [{"start": 1.0, "end": 1.1, "score": np.float64(3)}, {"start": 0.2, "end": 0.3}], "Mine", "CH1")
    assert r["name"] == "my-causal-one" and [e["start"] for e in r["events"]] == [0.2, 1.0]
    detect.save_result(ts, r)
    assert detect.load_results(ts)["my-causal-one"]["label"] == "Mine"
    with pytest.raises(ValueError, match="taken"):
        detect.make_result(ts, "swr", [])


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as r:
        body = r.read()
    return body.decode() if ".csv" in path else json.loads(body)


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_viewer_endpoints_one_recording_and_all(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    for d in ("one", "two"):
        core_checks.make_fake_glance(tmp_path / "data" / d)
    srv = server.DataServer(("127.0.0.1", 0), None)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        srv.set_root(tmp_path / "data")
        found = [s for s in srv.list_sessions() if "110" in s["path"]]
        assert len(found) == 2
        for s in found:
            srv.open_session(s["path"], stream=next(x for x in s["streams"] if "Broadband" in x))
            t0 = float(srv.ts.t[0])
            ev = [{"start": t0 + x, "end": t0 + x + .05, "score": k} for k, x in enumerate((1, 3, 5), 1)]
            for name, e in (("mine", ev), ("other", ev[:1])):
                r = detect.make_result(srv.ts, name, e, channel=srv.ts.names[0])
                detect.save_result(srv.ts, r); srv.detections[r["name"]] = r
            assert _get(port, "/api/benchmark?runs=mine,other")["labels"] is None
            with pytest.raises(urllib.error.HTTPError) as err:
                _post(port, "/api/labels", {"text": "t,label\n99999,yes\n", "name": "x.csv"})
            assert "another one" in err.value.read().decode()
            text = "t,start,end,label\n" + "".join(f"{t0 + x + .02},{t0 + x},{t0 + x + .04},{lab}\n" for x, lab in ((1, "yes"), (3, "no"), (7, "yes")))
            assert _post(port, "/api/labels", {"text": text, "name": "day.csv"})["labels"]["yes"] == 2
        one = _get(port, "/api/benchmark?runs=mine,other")
        assert [(r["tp"], r["fp"], r["fn"]) for r in one["rows"]] == [(1, 1, 1), (1, 0, 1)] and one["labels"]["source"] == "day.csv"
        both = _get(port, "/api/benchmark?runs=mine,other&scope=all")
        assert len(both["recordings"]) == 2 and both["rows"][0]["tp"] == 2
        assert _get(port, "/api/benchmark.csv?runs=mine,other&scope=all").startswith("algorithm,")
        pulses = next(n for n, r in srv.detections.items() if r.get("online"))
        both = _get(port, f"/api/benchmark?runs=mine,{pulses}&scope=all")                # pulses of the recording that is not open
        assert len(both["recordings"]) == 2 and both["rows"][1]["online"]
        assert _get(port, "/api/event?det=mine&index=0&features=0")["det"] == "mine"     # an outside run opens in the Events tab
        assert _get(port, "/api/detections")["labels"]["source"] == "day.csv"
        srv.open_session(found[0]["path"], stream=srv.ts.stream)
        assert srv.labels.counts()["yes"] == 2                                            # kept with the recording
        assert _post(port, "/api/labels", {"remove": True})["labels"] is None
    finally:
        srv.shutdown(); srv.server_close()


def test_a_labelled_sample_estimates_what_labelling_everything_would_give():
    # detector a: 40 detections on reviewed candidates (30 real), 300 nobody reviewed of which every fourth is real;
    # detector b shares 100 of those and has 50 of its own, none real
    real = lambda t: t < 30 or (100 <= t < 400 and t % 4 == 0)
    seen = B.read_labels(io.StringIO("id,t,start,end,label\n" + "".join(f"{t},{t},{t},{t}.05,{'yes' if real(t) else 'no'}\n" for t in range(40))))
    a = run(*[(t, t + 0.04, 1) for t in [*range(40), *range(100, 400)]], name="a")
    b = run(*[(t + 0.02, t + 0.06, 1) for t in [*range(100, 200), *range(500, 550)]], name="b")
    res = {"b": b, "a": a}
    pool_a, rec_b, share = [], [], []
    for seed in range(40):
        smp = B.sample_unreviewed(res, seen, per_stratum=30, seed=seed)
        assert [e["id"] for e in smp] == list(range(60)) and {e["stratum"]: e["stratum_size"] for e in smp} == {"b": 150, "a": 200}
        text = "id,t,label\n" + "".join(f"{e['id']},{e['start']},{'yes' if real(int(e['start'])) else 'no'}\n" for e in smp)
        ext = "id,start,end,stratum,stratum_size\n" + "".join(f"{e['id']},{e['start']},{e['end']},{e['stratum']},{e['stratum_size']}\n" for e in smp)
        new = B.read_labels(io.StringIO(text), extents=io.StringIO(ext))
        both = B.read_labels(io.StringIO(B.labels_csv(seen, new)))
        assert len(both) == 100 and both.weight.sum() == pytest.approx(40 + 350)
        s = B.score(a, both, 600.0)
        pool_a.append(s["precision"]); share.append(s["represented_share"])
        rec_b.append(B.score(b, both, 600.0)["recall"])
    assert np.mean(pool_a) == pytest.approx((30 + 75) / 340, abs=0.02)      # labelled outright it would be 31 %, not the 75 % of the reviewed part
    assert np.mean(rec_b) == pytest.approx(25 / (30 + 75), abs=0.03)
    assert np.mean(share) == pytest.approx(1.0, abs=0.05)
    assert B.score(a, seen, 600.0)["precision"] == 0.75 and B.score(a, seen, 600.0)["represented_share"] == pytest.approx(40 / 340)


def test_a_half_finished_sample_is_weighted_by_what_is_labelled():
    ext = "id,start,end,hb_start,stratum,stratum_size\n" + "".join(f"{i},{i},{i}.05,{i}.01,a,100\n" for i in range(10))
    lab = B.read_labels(io.StringIO("id,t,label\n" + "".join(f"{i},{i}.02,{'yes' if i < 4 else ''}\n" for i in range(10))), extents=io.StringIO(ext))
    assert list(lab.weight[:4]) == [25.0] * 4 and lab.end[0] == 0.05 and lab.onset[2] == pytest.approx(2.01)
    s = B.score(run(*[(i, i + 0.04, 1) for i in range(100)]), lab, 100.0)
    assert (s["tp"], s["fp"], s["represented_share"]) == (4, 0, 1.0)
