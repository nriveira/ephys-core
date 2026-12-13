"""Animal position from behaviour video: a basic centre-of-mass tracker behind a small interface.

Everything downstream (speed, travel direction, IMU checks) works on a :class:`Track`: one row per
video frame with ``x``, ``y`` in full-resolution image pixels (origin top left, y down), a quality
value and, once the video is synced, ``t`` on the acquisition clock. Any tracker that returns a
``Track`` can replace the built-in one:

- :class:`CentroidTracker`: background subtraction (median of frames spread over the video),
  largest foreground blob inside an optional arena ROI, intensity-weighted centroid. No model, no
  training; good enough for the body centre of one animal on a static background.
- :func:`load_dlc_csv`: DeepLabCut CSV output, centre of chosen body parts (for when keypoint
  labelling exists; SLEAP's analysis CSV can be added the same way).

Frames are decoded by ``ffmpeg`` (must be on ``PATH``); raw MJPEG streams are read with ``-f mjpeg``.
The per-frame step (:meth:`CentroidTracker.locate`) is plain numpy/scipy so it can be tested on
synthetic frames without ffmpeg.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Protocol

import numpy as np
from scipy import ndimage as ndi


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """Per-frame position. ``x``/``y`` are full-resolution pixels; NaN where the animal was not found."""
    frame: np.ndarray
    x: np.ndarray
    y: np.ndarray
    quality: np.ndarray                      # tracker-specific: blob area (px) or keypoint likelihood
    t: np.ndarray | None = None              # seconds on the acquisition clock, once synced
    source: str = ""
    meta: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)   # more per-frame columns, e.g. body_angle, elongation

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def found(self) -> np.ndarray:
        return np.isfinite(self.x) & np.isfinite(self.y)

    def with_times(self, t: np.ndarray) -> "Track":
        """Attach frame times (e.g. from the LED/TTL sync); ``t`` is indexed by frame number."""
        t = np.asarray(t, float)
        return Track(self.frame, self.x, self.y, self.quality, t[self.frame], self.source, dict(self.meta), dict(self.extra))

    def filled(self, max_gap: int = 15) -> "Track":
        """Linear interpolation over gaps of at most ``max_gap`` frames; longer gaps stay NaN."""
        x, y = self.x.copy(), self.y.copy()
        ok = self.found
        if ok.sum() < 2:
            return self
        idx = np.arange(len(x))
        xi, yi = np.interp(idx, idx[ok], x[ok]), np.interp(idx, idx[ok], y[ok])
        # length of the NaN run each sample belongs to
        run = np.zeros(len(x), int)
        bad = ~ok
        if bad.any():
            edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                run[a:b] = b - a
        fill = bad & (run <= max_gap) & (idx > idx[ok][0]) & (idx < idx[ok][-1])
        x[fill], y[fill] = xi[fill], yi[fill]
        return Track(self.frame, x, y, self.quality, self.t, self.source, dict(self.meta), dict(self.extra))

    def velocity(self, smooth_s: float = 0.15, px_per_cm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(vx, vy) after Gaussian smoothing of the positions (sigma ``smooth_s``). Units: px/s, or cm/s
        with ``px_per_cm``. Image axes (vy > 0 = moving down the image). Needs ``t`` (or meta['fps'])."""
        t = self.t if self.t is not None else self.frame / float(self.meta.get("fps", 30.0))
        fps = 1.0 / np.median(np.diff(t))
        tr = self.filled()
        ok = tr.found
        sig = max(smooth_s * fps, 1e-6)
        out = []
        for v in (tr.x, tr.y):
            vv = np.where(ok, v, 0.0)
            w = ndi.gaussian_filter1d(ok.astype(float), sig)
            s = ndi.gaussian_filter1d(vv, sig) / np.where(w > 1e-6, w, np.nan)
            out.append(np.gradient(s, t))
        vx, vy = out
        vx[~ok] = np.nan; vy[~ok] = np.nan
        if px_per_cm:
            vx, vy = vx / px_per_cm, vy / px_per_cm
        return vx, vy

    def speed(self, smooth_s: float = 0.15, px_per_cm: float | None = None) -> np.ndarray:
        vx, vy = self.velocity(smooth_s, px_per_cm)
        return np.hypot(vx, vy)

    def heading(self, smooth_s: float = 0.15) -> np.ndarray:
        """Travel direction in radians, counter-clockwise from image-right with image-up positive
        (the frame seen by an overhead camera with world up toward it)."""
        vx, vy = self.velocity(smooth_s)
        return np.arctan2(-vy, vx)

    # --- files ------------------------------------------------------------------------------
    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        cols = [self.frame, self.x, self.y, self.quality] + ([self.t] if self.t is not None else []) + list(self.extra.values())
        hdr = ",".join(["frame", "x", "y", "quality"] + (["t"] if self.t is not None else []) + list(self.extra))
        fmt = ["%d", "%.3f", "%.3f", "%.3f"] + (["%.6f"] if self.t is not None else []) + ["%.4f"] * len(self.extra)
        np.savetxt(path, np.column_stack(cols), delimiter=",", header=hdr, comments="", fmt=fmt)
        path.with_suffix(".json").write_text(json.dumps({"source": self.source, **self.meta}, indent=2, default=str))
        return path

    @classmethod
    def from_csv(cls, path: str | Path) -> "Track":
        path = Path(path)
        with open(path) as fh:
            names = fh.readline().strip().split(",")
        a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        col = {n: a[:, i] for i, n in enumerate(names)}
        meta_p = path.with_suffix(".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        q = col.get("quality", col.get("area", np.ones(len(a))))
        extra = {k: v for k, v in col.items() if k not in ("frame", "x", "y", "quality", "area", "t")}
        return cls(col["frame"].astype(int), col["x"], col["y"], q, col.get("t"), meta.pop("source", ""), meta, extra)

    def transformed(self, H: np.ndarray, unit: str = "cm") -> "Track":
        """Positions mapped through a 3×3 homography (see :func:`homography`), e.g. image px -> arena cm.
        Per-frame ``extra`` columns are kept as they are (angles stay in image axes)."""
        xy1 = np.c_[self.x, self.y, np.ones(len(self.x))] @ np.asarray(H, float).T
        meta = dict(self.meta, unit=unit, homography=np.asarray(H).tolist())
        return Track(self.frame, xy1[:, 0] / xy1[:, 2], xy1[:, 1] / xy1[:, 2], self.quality, self.t, self.source, meta, dict(self.extra))


class Tracker(Protocol):
    """Anything that turns a video into a :class:`Track`."""
    def track(self, video: str | Path) -> Track: ...


# ---------------------------------------------------------------------------
# Video decoding
# ---------------------------------------------------------------------------

def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg") or next((p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if Path(p).exists()), None)
    if exe is None:
        raise RuntimeError("ffmpeg not found on PATH (needed to decode video)")
    return exe


def _input_args(video: Path) -> list[str]:
    return (["-f", "mjpeg"] if video.suffix.lower() in (".mjpeg", ".mjpg") else []) + ["-i", str(video)]


def video_size(video: str | Path) -> tuple[int, int]:
    """(width, height) of the first frame."""
    video = Path(video)
    exe = _ffmpeg()
    probe = shutil.which("ffprobe") or str(Path(exe).with_name("ffprobe"))
    out = subprocess.run([probe, "-v", "error", *(["-f", "mjpeg"] if video.suffix.lower() in (".mjpeg", ".mjpg") else []),
                          "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def read_frames(video: str | Path, downscale: int = 1, every: int = 1) -> Iterator[np.ndarray]:
    """Grey uint8 frames (H/downscale × W/downscale), every ``every``-th frame, streamed from ffmpeg."""
    video = Path(video)
    w, h = video_size(video)
    W, H = w // downscale, h // downscale
    vf = ([f"select=not(mod(n\\,{every}))"] if every > 1 else []) + [f"scale={W}:{H}:flags=area", "format=gray"]
    p = subprocess.Popen([_ffmpeg(), "-v", "error", *_input_args(video), "-vf", ",".join(vf),
                          *(["-vsync", "0"] if every > 1 else []), "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    try:
        while True:
            b = p.stdout.read(W * H)
            if len(b) < W * H:
                break
            yield np.frombuffer(b, np.uint8).reshape(H, W)
    finally:
        p.stdout.close(); p.wait()


# ---------------------------------------------------------------------------
# Centre-of-mass tracker
# ---------------------------------------------------------------------------

@dataclass
class CentroidTracker:
    """Background subtraction + largest blob.

    roi:        (x0, y0, x1, y1) in full-resolution pixels; only this box is searched (the arena).
    threshold:  grey-level difference from the background that counts as foreground.
    downscale:  integer decimation before tracking (2 = half resolution); positions are returned in
                full-resolution pixels.
    bg_every:   background = median of every ``bg_every``-th frame. Works when the animal moves
                around; for a mostly still animal pass ``background`` from an empty-arena clip.
    """
    roi: tuple[int, int, int, int] | None = None
    threshold: float = 12.0
    min_area: int = 40
    open_iter: int = 2
    downscale: int = 2
    bg_every: int = 137
    background: np.ndarray | None = None

    def fit_background(self, video: str | Path) -> np.ndarray:
        self.background = np.median(np.stack(list(read_frames(video, self.downscale, self.bg_every))), 0).astype(np.float32)
        return self.background

    def _roi_mask(self, shape) -> np.ndarray | None:
        if self.roi is None:
            return None
        m = np.zeros(shape, bool)
        x0, y0, x1, y1 = (int(round(v / self.downscale)) for v in self.roi)
        m[max(y0, 0):y1, max(x0, 0):x1] = True
        return m

    def locate(self, frame: np.ndarray, roi_mask: np.ndarray | None = None) -> tuple[float, ...]:
        """(x, y, area, axis_angle, elongation) of the largest foreground blob in one (downscaled) frame, in
        that frame's pixels. axis_angle = the blob's long axis in radians, counter-clockwise from image-right
        with image-up positive, in [-pi/2, pi/2) (a body axis has no front/back); elongation = long/short
        axis ratio from the intensity-weighted second moments."""
        d = np.abs(frame.astype(np.float32) - self.background)
        if roi_mask is not None:
            d[~roi_mask] = 0
        m = d > self.threshold
        if self.open_iter:
            m = ndi.binary_opening(m, iterations=self.open_iter)
        lab, n = ndi.label(m)
        if n == 0:
            return np.nan, np.nan, 0.0, np.nan, np.nan
        area = ndi.sum(m, lab, range(1, n + 1))
        k = int(np.argmax(area)) + 1
        if area[k - 1] < self.min_area:
            return np.nan, np.nan, float(area[k - 1]), np.nan, np.nan
        cy, cx = ndi.center_of_mass(d * (lab == k))
        w = d * (lab == k)
        yy, xx = np.nonzero(w)
        ww = w[yy, xx]; ww = ww / ww.sum()
        dx, dy = xx - cx, -(yy - cy)                      # image-up positive
        cxx, cyy, cxy = (ww * dx * dx).sum(), (ww * dy * dy).sum(), (ww * dx * dy).sum()
        ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
        tr_, det = cxx + cyy, cxx * cyy - cxy * cxy
        disc = np.sqrt(max(tr_ * tr_ / 4 - det, 0.0))
        l1, l2 = tr_ / 2 + disc, max(tr_ / 2 - disc, 1e-9)
        ang = (ang + np.pi / 2) % np.pi - np.pi / 2
        return float(cx), float(cy), float(area[k - 1]), float(ang), float(np.sqrt(l1 / l2))

    def track_frames(self, frames: Iterable[np.ndarray]) -> Track:
        if self.background is None:
            raise ValueError("no background: call fit_background(video) or pass background=")
        mask = self._roi_mask(self.background.shape)
        rows = [self.locate(f, mask) for f in frames]
        a = np.array(rows, float).reshape(-1, 5)
        s = self.downscale
        # pixel centres: a downscaled pixel i covers full-res pixels [i*s, (i+1)*s)
        return Track(np.arange(len(a)), (a[:, 0] + 0.5) * s - 0.5, (a[:, 1] + 0.5) * s - 0.5, a[:, 2] * s * s,
                     source="CentroidTracker",
                     meta={"roi": self.roi, "threshold": self.threshold, "min_area": self.min_area,
                           "downscale": s, "quality": "blob area (full-res px)"},
                     extra={"body_angle": a[:, 3], "elongation": a[:, 4]})

    def track(self, video: str | Path) -> Track:
        if self.background is None:
            self.fit_background(video)
        tr = self.track_frames(read_frames(video, self.downscale))
        tr.meta["video"] = str(video)
        return tr


# ---------------------------------------------------------------------------
# Keypoint trackers' output
# ---------------------------------------------------------------------------

def load_dlc_csv(path: str | Path, bodyparts: list[str] | None = None, min_likelihood: float = 0.6) -> Track:
    """DeepLabCut CSV (scorer / bodyparts / coords header rows) as a Track at the mean of ``bodyparts``
    (all of them by default), ignoring points below ``min_likelihood``. Quality = mean likelihood."""
    path = Path(path)
    with open(path) as fh:
        hdr = [fh.readline().strip().split(",") for _ in range(3)]
    a = np.genfromtxt(path, delimiter=",", skip_header=3)
    parts, coords = hdr[1], hdr[2]
    names = sorted(set(parts[1:])) if bodyparts is None else bodyparts
    xs, ys, ls = [], [], []
    for bp in names:
        cols = {coords[i]: i for i in range(1, len(parts)) if parts[i] == bp}
        lk = a[:, cols["likelihood"]]
        good = lk >= min_likelihood
        xs.append(np.where(good, a[:, cols["x"]], np.nan)); ys.append(np.where(good, a[:, cols["y"]], np.nan)); ls.append(lk)
    with np.errstate(invalid="ignore"):
        x, y = np.nanmean(xs, 0), np.nanmean(ys, 0)
    return Track(a[:, 0].astype(int), x, y, np.mean(ls, 0), source="DeepLabCut", meta={"bodyparts": names, "file": str(path)})


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3×3 projective map taking 4+ ``src`` points (e.g. arena corners in image px) to ``dst``
    (the same corners in cm), by the direct linear transform (least squares for more than 4)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    return H / H[2, 2]


def px_per_cm(p1: tuple[float, float], p2: tuple[float, float], distance_cm: float) -> float:
    """Image scale from two points a known distance apart (e.g. two arena corners)."""
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]) / distance_cm)
