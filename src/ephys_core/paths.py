"""Where the data lives: one data root per machine, recordings named relative to it.

The root is resolved, first match wins, from

1. ``$EPHYS_DATA_ROOT``
2. ``data_root = "..."`` in ``$EPHYS_CONFIG`` or ``~/.config/ephys/paths.toml``
   (``$XDG_CONFIG_HOME/ephys/paths.toml`` when that is set)

    # ~/.config/ephys/paths.toml
    data_root = "/Volumes/Extreme/RippleDetection"

Configs and code name recordings relative to the root (``data("U1/2026-10-31_11-39-23")``), so
moving the data means changing one line on one machine. When the root is on an external drive that
is not plugged in, :func:`data_root` raises :class:`DataRootNotFound` with a message that says so,
instead of an analysis failing later on a missing file.

    ephys-paths                  # show where the root comes from and whether it is reachable
    ephys-paths --init /Volumes/Extreme/RippleDetection   # write the config file
"""
from __future__ import annotations

import argparse
import os
import sys
import tomllib
from pathlib import Path

ENV_ROOT = "EPHYS_DATA_ROOT"
ENV_CONFIG = "EPHYS_CONFIG"


class DataRootNotFound(FileNotFoundError):
    """The data root is not configured, or is configured but not reachable (drive not mounted)."""


def config_file() -> Path:
    """The per-machine config file (it need not exist)."""
    env = os.environ.get(ENV_CONFIG)
    if env:
        return Path(env).expanduser()
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "ephys" / "paths.toml"


def read_config() -> dict:
    p = config_file()
    if not p.exists():
        return {}
    try:
        return tomllib.loads(p.read_text())
    except tomllib.TOMLDecodeError as e:
        raise DataRootNotFound(f"{p} is not valid TOML: {e}") from e


def configured_root() -> tuple[Path | None, str]:
    """(root, where it came from) without checking that it exists. ``root`` is None when nothing is set."""
    env = os.environ.get(ENV_ROOT)
    if env:
        return Path(env).expanduser(), f"${ENV_ROOT}"
    cfg = read_config()
    if cfg.get("data_root"):
        return Path(str(cfg["data_root"])).expanduser(), str(config_file())
    return None, ""


def _volume_of(path: Path) -> Path | None:
    """``/Volumes/<name>`` (macOS) or ``/media/<user>/<name>``, ``/mnt/<name>`` (Linux) if the path is on one."""
    parts = path.parts
    if len(parts) >= 3 and parts[1] == "Volumes":
        return Path(*parts[:3])
    if len(parts) >= 4 and parts[1] in ("media", "run") and parts[2] != "media":
        return Path(*parts[:4])
    if len(parts) >= 3 and parts[1] == "mnt":
        return Path(*parts[:3])
    return None


def data_root(check: bool = True) -> Path:
    """The data root. With ``check`` (the default) it must exist, else :class:`DataRootNotFound`."""
    root, source = configured_root()
    if root is None:
        raise DataRootNotFound(
            "no data root configured. Set it once per machine with\n"
            f"    ephys-paths --init /path/to/data      (writes {config_file()})\n"
            f"or export {ENV_ROOT}=/path/to/data")
    if check and not root.is_dir():
        vol = _volume_of(root)
        if vol is not None and not vol.exists():
            raise DataRootNotFound(
                f"the data drive is not mounted: {vol} does not exist.\n"
                f"Plug in the drive and try again (data root {root}, from {source}).")
        raise DataRootNotFound(f"data root {root} (from {source}) does not exist or is not a folder")
    return root


def data(rel: str | Path, must_exist: bool = True) -> Path:
    """A recording or folder named relative to the data root. An absolute path is kept as it is."""
    rel = Path(rel).expanduser()
    path = rel if rel.is_absolute() else data_root(check=True) / rel
    if must_exist and not path.exists():
        raise FileNotFoundError(f"{path} not found under the data root")
    return path


def relative(path: str | Path) -> Path:
    """``path`` relative to the data root when it is under it (for writing configs), else unchanged."""
    path = Path(path).expanduser().resolve()
    root, _ = configured_root()
    if root is not None:
        try:
            return path.relative_to(root.expanduser().resolve())
        except ValueError:
            pass
    return path


def is_available() -> bool:
    """True when a data root is configured and reachable (use to skip work, e.g. in tests)."""
    try:
        data_root(check=True)
        return True
    except DataRootNotFound:
        return False


def write_config(root: str | Path, path: Path | None = None) -> Path:
    """Write (or update) ``data_root`` in the config file, keeping any other keys."""
    path = path or config_file()
    keep = {}
    if path.exists():
        keep = {k: v for k, v in tomllib.loads(path.read_text()).items() if k != "data_root"}
    lines = [f"data_root = {_toml_str(str(Path(root).expanduser()))}"]
    for k, v in keep.items():
        if isinstance(v, str):
            lines.append(f"{k} = {_toml_str(v)}")
        elif isinstance(v, (bool, int, float)):
            lines.append(f"{k} = {str(v).lower() if isinstance(v, bool) else v}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _toml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ephys-paths", description="Show or set the ephys data root.")
    p.add_argument("--init", metavar="ROOT", help="write ROOT as data_root in the config file")
    args = p.parse_args(argv)
    if args.init:
        print(f"wrote {write_config(args.init)}")
    root, source = configured_root()
    print(f"config file: {config_file()}{'' if config_file().exists() else ' (not present)'}")
    if root is None:
        print("data root:   not configured")
        return 1
    print(f"data root:   {root}  (from {source})")
    try:
        data_root(check=True)
        print("status:      reachable")
        return 0
    except DataRootNotFound as e:
        print(f"status:      NOT reachable\n{e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
