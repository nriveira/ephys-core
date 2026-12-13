"""tracking: centroid tracker on synthetic frames, Track maths, CSV round trips. No video files, no ffmpeg."""
from __future__ import annotations

import numpy as np
import pytest

from ephys_core.tracking import CentroidTracker, Track, load_dlc_csv, px_per_cm


def _frames(n=60, H=60, W=80, r=4, noise=2.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    bg = 40 + 10 * np.sin(xx / 7.0)
    cx = 15 + 0.8 * np.arange(n); cy = 30 + 5 * np.sin(np.arange(n) / 8)
    out = []
    for i in range(n):
        f = bg + rng.normal(0, noise, bg.shape)
        f[(xx - cx[i]) ** 2 + (yy - cy[i]) ** 2 <= r * r] = 200
        f[2:6, 70:78] = 200 if i % 2 else 40          # a blinking light outside the ROI
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return out, bg.astype(np.float32), cx, cy


def test_centroid_follows_blob_and_respects_roi():
    frames, bg, cx, cy = _frames()
    tr = CentroidTracker(roi=(0, 10, 80, 60), threshold=30, min_area=10, open_iter=1, downscale=1, background=bg).track_frames(frames)
    assert tr.found.all()
    assert np.abs(tr.x - cx).max() < 0.6 and np.abs(tr.y - cy).max() < 0.6


def test_downscale_returns_full_res_pixels():
    frames, bg, cx, cy = _frames()
    small = [f.reshape(30, 2, 40, 2).mean((1, 3)).astype(np.uint8) for f in frames]
    bgs = bg.reshape(30, 2, 40, 2).mean((1, 3))
    tr = CentroidTracker(roi=(0, 10, 80, 60), threshold=30, min_area=3, open_iter=0, downscale=2, background=bgs).track_frames(small)
    assert np.nanmax(np.abs(tr.x - cx)) < 1.0 and np.nanmax(np.abs(tr.y - cy)) < 1.0


def test_no_blob_gives_nan():
    frames, bg, *_ = _frames()
    tr = CentroidTracker(threshold=30, downscale=1, background=bg).track_frames([bg.astype(np.uint8)])
    assert not tr.found.any()


def test_speed_heading_and_fill():
    n = 300; t = np.arange(n) / 30.0
    x = 100 + 30 * t; y = 200 - 30 * t                 # up-right in the image at 30*sqrt(2) px/s
    x[100:105] = np.nan
    tr = Track(np.arange(n), x, y, np.ones(n), t=t)
    assert tr.filled(max_gap=10).found.all() and not tr.filled(max_gap=3).found.all()
    sp = tr.filled().speed(0.1)
    assert np.allclose(sp[20:-20], 30 * np.sqrt(2), rtol=1e-3)
    assert np.allclose(tr.filled().heading(0.1)[20:-20], np.pi / 4, atol=1e-3)
    assert np.allclose(tr.filled().speed(0.1, px_per_cm=px_per_cm((0, 0), (30, 40), 10))[20:-20], 30 * np.sqrt(2) / 5, rtol=1e-3)


def test_csv_round_trip_and_times(tmp_path):
    tr = Track(np.arange(5), np.arange(5.0), np.arange(5.0) * 2, np.ones(5), source="x", meta={"fps": 30})
    tr = tr.with_times(np.arange(10) * 0.5 + 3)
    back = Track.from_csv(tr.to_csv(tmp_path / "trk.csv"))
    assert np.allclose(back.t, [3, 3.5, 4, 4.5, 5]) and back.source == "x" and back.meta["fps"] == 30


def test_dlc_csv(tmp_path):
    p = tmp_path / "dlc.csv"
    p.write_text("scorer,s,s,s,s,s,s\nbodyparts,nose,nose,nose,tail,tail,tail\ncoords,x,y,likelihood,x,y,likelihood\n"
                 "0,10,20,0.9,30,40,0.95\n1,12,22,0.1,32,42,0.99\n")
    tr = load_dlc_csv(p)
    assert np.allclose(tr.x, [20, 32]) and np.allclose(tr.y, [30, 42])


def test_body_axis_of_an_elongated_blob():
    H, W = 60, 80
    yy, xx = np.mgrid[:H, :W]
    bg = np.full((H, W), 40.0, np.float32)
    for deg in (0, 30, 60, -45):
        a = np.radians(deg); X, Y = xx - 40, -(yy - 30)          # image-up positive
        u = X * np.cos(a) + Y * np.sin(a); v = -X * np.sin(a) + Y * np.cos(a)   # u along direction deg, v across
        f = bg.copy(); f[(u / 12) ** 2 + (v / 4) ** 2 <= 1] = 200
        x, y, area, ang, el = CentroidTracker(threshold=30, open_iter=0, min_area=5, downscale=1, background=bg).locate(f.astype(np.uint8))
        assert abs(np.degrees(ang) - deg) < 2 and 2.5 < el < 3.5


def test_homography_maps_corners_and_track(tmp_path):
    from ephys_core.tracking import homography
    src = [(10, 20), (110, 25), (115, 125), (12, 120)]; dst = [(0, 0), (100, 0), (100, 100), (0, 100)]
    Hm = homography(src, dst)
    tr = Track(np.arange(4), np.array([p[0] for p in src], float), np.array([p[1] for p in src], float), np.ones(4),
               extra={"body_angle": np.zeros(4)})
    tc = tr.transformed(Hm)
    assert np.allclose(np.c_[tc.x, tc.y], dst, atol=1e-6) and tc.meta["unit"] == "cm"
    back = Track.from_csv(tc.to_csv(tmp_path / "t.csv"))
    assert "body_angle" in back.extra
