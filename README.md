# ephys-core

The shared Python library behind the hippocampal ephys analysis repos (where-am-i, swr-events,
behavior-sync, swr-detection, latency-testing). It loads Open Ephys recordings, knows the probe
geometry, checks channels, filters, computes CSD, detects sharp-wave ripples, theta, dentate spikes
and stimulus artefacts, and builds the HTML figure pages every analysis repo writes.

It started as the `dataanalyzer/` package of [DataAnalyzer](https://github.com/nriveira/DataAnalyzer),
with the duplicate loader, probe, channel and filter code of `swr_analysis` merged in.

## Install

```bash
uv sync                          # this repo, with the dev tools (pytest, matplotlib)
uv run pytest                    # 60 tests on synthetic data, no drive needed
```

From an analysis repo, depend on it from GitHub, and use the sibling folder while you work on both:

```toml
[project]
dependencies = ["ephys-core[plots]"]

[tool.uv.sources]
ephys-core = { git = "https://github.com/nriveira/ephys-core" }
# while editing both side by side:
# ephys-core = { path = "../ephys-core", editable = true }
```

Extras: `plots` (matplotlib, for `report.figure`), `viewer` (the browser viewer, stdlib only),
`sorting` (spikeinterface + MountainSort5).

## The data root (external drive)

Recordings are named relative to one data root per machine, never by absolute path in code.
Set it once:

```bash
uv run ephys-paths --init /Volumes/Extreme/RippleDetection   # writes ~/.config/ephys/paths.toml
uv run ephys-paths                                           # where it comes from, and whether it is mounted
```

`$EPHYS_DATA_ROOT` overrides the file for one shell. In code:

```python
from ephys_core import paths, load

rec = load(paths.data("U1/2026-10-31_11-39-23/Record Node 110"))
```

If the drive is unplugged, `paths.data_root()` stops at once with
`DataRootNotFound: the data drive is not mounted: /Volumes/Extreme does not exist`.
Use `paths.is_available()` to skip work that needs it.

## Modules

| Module | What it does |
| --- | --- |
| `io` | `TimeSeries` and `load()`: Open Ephys binary (memory-mapped, both GLANCE and single-stream layouts, TTLs from every Record Node), CSV/NPY/NPZ, `synthetic()` |
| `paths` | data root from `$EPHYS_DATA_ROOT` or `~/.config/ephys/paths.toml`; clear error when the drive is not mounted |
| `probe` | probe geometry (A1x32-Poly2, A4x8, probeinterface JSON, CSV); `depth_layout()` for shallow-to-deep channel lists |
| `channels` | channel quality flags relative to depth neighbours; interpolating bad channels |
| `analysis` | filters (`bandpass`, `remove_line`, `envelope`), spectra, multitaper spectrogram, the `@analysis` registry |
| `signal` | `ripple_band`, `smooth`, `robust_z`, `fill_gap`, `decimate_session` (merged from `swr_analysis`) |
| `csd` | current source density and the layer estimate |
| `swr` | `swr_nss` (standard offline ripple detector) and `swr_laminar` |
| `detect` | detector registry, theta, immobility, online-detection pulses, `compare` |
| `dentate`, `stim`, `phase`, `features`, `triggered`, `sections` | dentate spikes, stimulus artefacts, theta phase, per-event features, triggered averages, recording sections |
| `spikes`, `sorting` | threshold spike detection; MountainSort5 sorting (needs the `sorting` extra) |
| `tracking` | animal position from behaviour video: `Track` (per-frame x, y, quality, synced times; speed, heading, CSV), `CentroidTracker` (background subtraction, largest blob in an arena ROI), `load_dlc_csv`; any tracker returning a `Track` plugs in |
| `causal_swr` | online-capable ripple detector: causal Butterworth bandpass → FIR-Hilbert power (trailing smoothing) → threshold crossing, with a noise-channel veto (must be a different channel) and an accelerometer veto; `detect_causal` returns every crossing with its veto reasons |
| `motion` | head-accelerometer movement: `dynamic_acceleration` (\|acc − gravity\|, causal by default so it works online), `window_mean`, `movement_gate` (veto events whose preceding 0.5 s moved more than a threshold, e.g. ripple detections during movement) |
| `review` | hand verification of detected events: `snippets` + `write_review` give a no-server page to step through candidates (laminar stacks, traces, fields) and label them 1 yes / 2 no / 3 unsure, exported as CSV |
| `report` | `Report`: a self-contained `index.html` that steps through a run's figures, tables and parameters |
| `viewer` | the browser viewer (`ephys-viewer`, `ephys-viewer --demo`) |

## HTML reports

```python
from ephys_core.report import Report

rep = Report("where_am_i · U1_20261031", "output/where_am_i/U1_20261031", params=cfg)
rep.section("CSD")
rep.figure(fig, "ripple_csd", caption="Ripple-triggered CSD")
rep.table(rows, caption="Layer estimate")
rep.write()      # output/where_am_i/U1_20261031/index.html
```

Arrow keys step through figures; `f` shows one at a time. `Report(..., embed=True)` puts the images
inside the page so it is one file to send.

## Viewer

```bash
uv run --extra viewer ephys-viewer                # opens the data root
uv run --extra viewer ephys-viewer --demo         # synthetic signal
```

Results the viewer saves still go to `<recording>/dataanalyzer/`, so sessions already analysed
keep their detections, channel flags and sorting.

## Moving code from DataAnalyzer

`import dataanalyzer.X` becomes `import ephys_core.X` for every core module. The server moved:
`dataanalyzer.server` is now `ephys_core.viewer.server`, `dataanalyzer.live` is
`ephys_core.viewer.live`, and `python serve.py` is `ephys-viewer`.

Not in the core, because each belongs to one analysis repo: `latency.py` (latency-testing),
`detect_swr.py` and `detect_spikes.py` (swr-detection), the notebooks and `projects/`.
