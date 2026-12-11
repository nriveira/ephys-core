"""Self-contained HTML pages that step through a run's figures.

Every analysis repo writes its results the same way: one folder per run, holding the figures and an
``index.html`` that shows them in order with a title, notes and the run's parameters. The page has no
external dependencies (figures are files next to it, or embedded), so the folder can be zipped, emailed
or opened straight from disk.

    from ephys_core.report import Report

    rep = Report("where_am_i · U1_20261031", out_dir, params=cfg)
    rep.section("Channel quality")
    rep.figure(fig, "csd", caption="Ripple-triggered CSD, sinks blue")   # a matplotlib Figure
    rep.image("depth.png", caption="Saved earlier")                       # an existing file in out_dir
    rep.table([{"layer": "pyr", "channel": "A_CH22"}], caption="Layer estimate")
    rep.text("Pyramidal layer at 1.05 mm above the tip.")
    rep.write()                                                           # -> out_dir/index.html

Keyboard: ← / → (or j / k) step between figures, ``f`` toggles one-at-a-time mode.
"""
from __future__ import annotations

import base64
import datetime as _dt
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

__all__ = ["Report", "Item"]

_SLUG = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(s: str) -> str:
    return _SLUG.sub("_", s).strip("_") or "fig"


@dataclass
class Item:
    kind: str                      # "section" | "figure" | "text" | "table" | "html"
    title: str = ""
    src: str = ""                  # figure: file name relative to the page, or a data: URI
    caption: str = ""
    body: Any = None


@dataclass
class Report:
    title: str
    out_dir: Path
    params: dict | None = None
    subtitle: str = ""
    formats: tuple[str, ...] = ("png",)    # what figure() saves; the first is shown on the page
    dpi: int = 150
    embed: bool = False                    # put figures in the page as data: URIs (one portable file)
    items: list[Item] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._names: set[str] = set()

    # -- content --------------------------------------------------------------
    def section(self, title: str, text: str = "") -> "Report":
        self.items.append(Item("section", title=title, body=text))
        return self

    def text(self, text: str) -> "Report":
        self.items.append(Item("text", body=text))
        return self

    def html(self, raw: str) -> "Report":
        """Raw HTML, inserted as is (your own markup only)."""
        self.items.append(Item("html", body=raw))
        return self

    def figure(self, fig: Any, name: str | None = None, caption: str = "", title: str = "",
               close: bool = True) -> Path:
        """Save a matplotlib figure into the run folder in every format of ``formats`` and add it."""
        name = self._unique(_slug(name or title or f"fig{len(self.items) + 1:02d}"))
        paths = []
        for fmt in self.formats:
            p = self.out_dir / f"{name}.{fmt}"
            fig.savefig(p, dpi=self.dpi, bbox_inches="tight")
            paths.append(p)
        if close:
            try:
                import matplotlib.pyplot as plt
                plt.close(fig)
            except ImportError:   # pragma: no cover - figure came from somewhere else
                pass
        self._add_image(paths[0], caption, title or name)
        return paths[0]

    def image(self, path: str | Path, caption: str = "", title: str = "") -> "Report":
        """An existing image (png, svg, jpg, gif). A relative path is taken inside the run folder."""
        p = Path(path)
        if not p.is_absolute():
            p = self.out_dir / p
        if not p.exists():
            raise FileNotFoundError(p)
        self._add_image(p, caption, title or p.stem)
        return self

    def table(self, rows: Iterable[dict] | Any, caption: str = "", title: str = "", max_rows: int = 500) -> "Report":
        """A list of dicts (or a pandas DataFrame) as an HTML table."""
        if hasattr(rows, "to_dict"):
            rows = rows.to_dict("records")
        rows = list(rows)[:max_rows]
        self.items.append(Item("table", title=title, caption=caption, body=rows))
        return self

    # -- output ---------------------------------------------------------------
    def write(self, name: str = "index.html") -> Path:
        path = self.out_dir / name
        path.write_text(self.render(), encoding="utf-8")
        return path

    def render(self) -> str:
        figs = [i for i in self.items if i.kind == "figure"]
        nav = "".join(
            f'<a href="#{html.escape(_slug(i.title))}">{html.escape(i.title)}</a>' for i in self.items
            if i.kind == "section")
        body = "\n".join(self._render_item(i) for i in self.items)
        params = ""
        if self.params:
            shown = {k: v for k, v in self.params.items() if not str(k).startswith("_")}
            params = ('<details class="params"><summary>Parameters</summary><pre>'
                      + html.escape(json.dumps(shown, indent=2, default=str)) + "</pre></details>")
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        sub = f'<p class="sub">{html.escape(self.subtitle)}</p>' if self.subtitle else ""
        return _PAGE.format(title=html.escape(self.title), sub=sub, stamp=stamp, n=len(figs),
                            nav=f'<nav>{nav}</nav>' if nav else "", params=params, body=body)

    # -- internals ------------------------------------------------------------
    def _unique(self, name: str) -> str:
        base, i = name, 2
        while name in self._names:
            name = f"{base}_{i}"
            i += 1
        self._names.add(name)
        return name

    def _add_image(self, p: Path, caption: str, title: str) -> None:
        if self.embed:
            mime = {"svg": "image/svg+xml", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                    "gif": "image/gif"}.get(p.suffix.lstrip(".").lower(), "image/png")
            src = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
        else:
            try:
                src = p.resolve().relative_to(self.out_dir.resolve()).as_posix()
            except ValueError:
                src = p.resolve().as_uri()
        self.items.append(Item("figure", title=title, src=src, caption=caption))

    def _render_item(self, i: Item) -> str:
        if i.kind == "section":
            txt = f"<p>{html.escape(i.body)}</p>" if i.body else ""
            return f'<h2 id="{html.escape(_slug(i.title))}">{html.escape(i.title)}</h2>{txt}'
        if i.kind == "text":
            return "".join(f"<p>{html.escape(p)}</p>" for p in str(i.body).split("\n\n"))
        if i.kind == "html":
            return str(i.body)
        if i.kind == "figure":
            cap = f"<figcaption>{html.escape(i.caption)}</figcaption>" if i.caption else ""
            return (f'<figure class="fig" data-title="{html.escape(i.title)}">'
                    f'<img src="{html.escape(i.src)}" alt="{html.escape(i.title)}" loading="lazy">{cap}</figure>')
        if i.kind == "table":
            rows = i.body or []
            cols: list[str] = []
            for r in rows:
                cols += [c for c in r if c not in cols]
            head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
            trs = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(r.get(c, '')))}</td>" for c in cols) + "</tr>"
                          for r in rows)
            cap = f"<caption>{html.escape(i.caption)}</caption>" if i.caption else ""
            return f'<table>{cap}<thead><tr>{head}</tr></thead><tbody>{trs}</tbody></table>'
        raise ValueError(i.kind)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --fg:#1d1d1f; --muted:#6e6e73; --line:#e5e5ea; --bg:#fff; --accent:#2f6fde; }}
@media (prefers-color-scheme: dark) {{ :root {{ --fg:#f2f2f7; --muted:#a1a1a6; --line:#3a3a3c; --bg:#1c1c1e; --accent:#6ea0ff; }} }}
body {{ font: 15px/1.5 -apple-system, system-ui, sans-serif; color:var(--fg); background:var(--bg);
       max-width: 1100px; margin: 0 auto; padding: 24px; }}
h1 {{ margin: 0 0 4px; font-size: 24px; }} .sub, .meta {{ color: var(--muted); margin: 0; }}
nav {{ position: sticky; top: 0; background: var(--bg); border-bottom: 1px solid var(--line); padding: 8px 0;
      margin: 12px 0; display: flex; gap: 14px; flex-wrap: wrap; z-index: 1; }}
nav a {{ color: var(--accent); text-decoration: none; }}
h2 {{ margin-top: 36px; border-bottom: 1px solid var(--line); padding-bottom: 4px; scroll-margin-top: 48px; }}
figure.fig {{ margin: 18px 0; padding: 8px; border: 1px solid var(--line); border-radius: 8px; }}
figure.fig.current {{ outline: 2px solid var(--accent); }}
figure.fig img {{ max-width: 100%; display: block; margin: 0 auto; background: #fff; }}
figcaption {{ color: var(--muted); font-size: 13px; margin-top: 6px; }}
table {{ border-collapse: collapse; margin: 14px 0; font-size: 13px; }}
th, td {{ border: 1px solid var(--line); padding: 3px 8px; text-align: left; }}
caption {{ caption-side: top; text-align: left; color: var(--muted); padding-bottom: 4px; }}
details.params pre {{ font-size: 12px; overflow-x: auto; }}
body.single figure.fig:not(.current) {{ display: none; }}
</style></head>
<body>
<h1>{title}</h1>{sub}
<p class="meta">{n} figures · built {stamp} · ← → to step, f for one at a time</p>
{params}
{nav}
{body}
<script>
const figs = [...document.querySelectorAll('figure.fig')]; let cur = -1;
function go(i) {{ if (!figs.length) return; cur = Math.max(0, Math.min(figs.length - 1, i));
  figs.forEach((f, j) => f.classList.toggle('current', j === cur));
  figs[cur].scrollIntoView({{block: 'center', behavior: 'smooth'}}); }}
document.addEventListener('keydown', e => {{
  if (e.target.closest('input,textarea')) return;
  if (e.key === 'ArrowRight' || e.key === 'j') go(cur + 1);
  else if (e.key === 'ArrowLeft' || e.key === 'k') go(cur - 1);
  else if (e.key === 'f') {{ document.body.classList.toggle('single'); go(Math.max(cur, 0)); }} }});
</script>
</body></html>
"""
