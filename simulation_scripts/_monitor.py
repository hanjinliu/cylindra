"""HTML page to track the progress of the simulation scripts, updated by a thread.

The page is `<name>_progress.html` in the output directory. It loads the contents from
`<name>_progress.js` repeatedly, so that no server is needed. The processes running at the
same time with the same output directory are shown in a single page.
"""

from __future__ import annotations

import html
import io
import json
import os
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl

INTERVAL = 3.0  # sec, of the update of the page
STATUS_SUFFIX = "_progress.json"
SummaryFunc = Callable[[pl.DataFrame], pl.DataFrame]


class ProgressMonitor:
    """Context manager that updates the page in a separate thread.

    Parameters
    ----------
    name : str
        Name of the script.
    csv_path : Path
        The CSV file of the errors, which is updated by the script.
    total : int
        Number of the simulations of this process.
    summary : callable
        Function that converts the errors into the summary, as `summarize` does. The
        "series" column is used as the legend if exists, otherwise "increment".
    label : str
        Description of this process.
    """

    def __init__(
        self, name: str, csv_path: Path, total: int, summary: SummaryFunc, label: str
    ):
        self.path = csv_path.parent / f"{name}_progress.html"
        self._status_path = csv_path.with_name(csv_path.stem + STATUS_SUFFIX)
        self._name = name
        self._summary = summary
        self._status = {
            "name": name, "label": label, "csv": csv_path.name, "state": "running",
            "stage": "starting", "done": 0, "total": total, "error": "",
            "started": time.time(), "updated": time.time(),
        }  # fmt: skip
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="monitor", daemon=True)
        self._page_created = False
        self._cache: tuple[object, str] = (None, "")

    def __enter__(self):
        self._thread.start()
        print(f"Progress: {self.path.resolve().as_uri()}", flush=True)
        return self

    def __exit__(self, exc_type, exc, _):
        if exc_type is None:
            state = "finished"
        elif issubclass(exc_type, Exception):
            state = "failed"
            self._status["error"] = f"{exc_type.__name__}: {exc}"
        else:  # KeyboardInterrupt etc.
            state = "stopped"
        self._status["state"] = state
        self._stop.set()
        self._thread.join()

    def set_stage(self, stage: str):
        """Set the description of what is being calculated."""
        self._status["stage"] = stage

    def advance(self):
        """Call this when a simulation is finished."""
        self._status["done"] += 1

    def _loop(self):
        running = True
        while running:
            running = not self._stop.is_set()
            # the simulation must not be affected by the errors here
            try:
                self._update(retry=0 if running else 10)
            except Exception:
                traceback.print_exc()
            self._stop.wait(INTERVAL)
        # another process that finished at the same time may have overwritten the page
        # with the old status of this process
        time.sleep(1.0)
        try:
            self._update(retry=10)
        except Exception:
            traceback.print_exc()

    def _update(self, retry: int):
        self._status["updated"] = time.time()
        _write(self._status_path, json.dumps(self._status), retry)
        statuses = self._read_statuses()
        body = self._render_results([self.path.with_name(s["csv"]) for s in statuses])
        script = _render_content(self._name, statuses, body)
        source = self.path.with_suffix(".js")
        _write(source, script, retry)
        if retry > 0 or not self._page_created:
            _write(self.path, _render_page(source.name, script), retry)
            self._page_created = True

    def _read_statuses(self) -> list[dict]:
        """Status of the processes that have been running at the same time."""
        out = list[dict]()
        for path in sorted(self.path.parent.glob("*" + STATUS_SUFFIX)):
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue  # being written by another process
            overlaps = status["updated"] > self._status["started"] - 30
            if status["name"] == self._name and overlaps:
                out.append(status)
        return out

    def _render_results(self, paths: list[Path]) -> str:
        paths = [p for p in paths if p.exists()]
        started = self._status["started"] - 30  # skip the results of the previous run
        stats = [(p, p.stat().st_mtime) for p in paths if p.stat().st_mtime > started]
        if stats and stats != self._cache[0]:
            try:
                # do not open by polars, to avoid locking the file
                dfs = [pl.read_csv(io.BytesIO(p.read_bytes())) for p, _ in stats]
                df = pl.concat(dfs, how="diagonal_relaxed")
                self._cache = (stats, _render_summary(df, self._summary(df)))
            except (OSError, pl.exceptions.PolarsError):
                pass  # being written, use the previous one
        return self._cache[1] or "<p class='muted'>No simulation is finished yet.</p>"


def _write(path: Path, text: str, retry: int):
    """Replace the file, which may be opened by other processes."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(retry + 1):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if i < retry:
                time.sleep(0.2)
    tmp.unlink(missing_ok=True)


def increment_label(suffix: str = "") -> pl.Expr:
    """Expression of the label of `bfactor_increment` used in the legend."""
    return pl.format("{}" + suffix, pl.col("increment").round(3)).str.replace(
        r"\.0\b", ""
    )


# Rendering ###################################################################

_STATES = {"running": "▶", "finished": "✓", "failed": "✕", "stopped": "■"}
_CSS = """
:root { color-scheme: light; --bg: #f7f7f7; --surface: #fff; --text: #191919;
  --muted: #666; --grid: #e4e4e4; --s0: #257de0; --s1: #f47230; --s2: #00b894;
  --s3: #f2a600; --track: #cce3fd; --good: #0aac23; --bad: #dc3c3d; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --bg: #111;
  --surface: #191919; --text: #efefef; --muted: #9c9c9c; --grid: #333; --s0: #338ced;
  --s1: #e76624; --s2: #00a888; --s3: #d28e05; --track: #383838; } }
body { margin: 0; padding: 20px; background: var(--bg); color: var(--text);
  font: 14px/1.5 system-ui, sans-serif; }
main { max-width: 1100px; margin: auto; }
h1 { font-size: 20px; margin: 0 12px 0 0; display: inline-block; }
h2 { font-size: 15px; margin: 0 0 8px; }
section { background: var(--surface); border-radius: 8px; padding: 16px; margin: 12px 0;
  overflow-x: auto; }
.muted { color: var(--muted); } .bad { color: var(--bad); }
.tiles { display: flex; flex-wrap: wrap; gap: 8px 36px; margin-bottom: 12px; }
.tiles b { display: block; font-size: 22px; font-weight: 600; }
.bar { height: 8px; border-radius: 4px; background: var(--track); overflow: hidden;
  min-width: 50px; }
.bar i { display: block; height: 100%; background: var(--s0); }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 3px 14px 3px 0; white-space: nowrap;
  border-bottom: 1px solid var(--grid); }
th { color: var(--muted); font-weight: 500; }
.panels { display: grid; gap: 8px 16px;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
.panels svg { width: 100%; max-width: 260px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-bottom: 8px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; }
svg text { fill: var(--muted); font-size: 11px; }
svg .title { fill: var(--text); font-size: 13px; }
"""
_JS = """
const main = document.querySelector("main");
let current = null, updated = 0, running = false;
function show(title, content, time, isRunning) {
  if (content !== current) main.innerHTML = current = content;
  [document.title, updated, running] = [title, time * 1000, isRunning];
  tick();
}
function tick() {
  const age = document.getElementById("age");
  const sec = Math.max(Math.round((Date.now() - updated) / 1000), 0);
  if (!age) return;
  age.textContent = running ? `updated ${sec} s ago` : "";
  if (running && sec > 60) age.textContent += " (not responding)";
  age.className = sec > 60 ? "bad" : "muted";
}
function load() {
  // tried again next time if the file is being replaced
  const script = document.createElement("script");
  script.src = `SOURCE?t=${Date.now()}`;
  script.onload = script.onerror = () => script.remove();
  document.head.append(script);
}
setInterval(tick, 1000); setInterval(load, INTERVAL);
"""


def _esc(value) -> str:
    return html.escape(str(value))


def _duration(sec: float) -> str:
    minutes, sec = divmod(int(sec), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {sec:02d}s"


def _bar(done: int, total: int) -> str:
    return f"<div class='bar'><i style='width:{100 * done / max(total, 1):.1f}%'></i></div>"  # fmt: skip


def _render_content(name: str, statuses: list[dict], body: str) -> str:
    """The script that shows the current status in the page."""
    now = time.time()
    states = [s["state"] for s in statuses]
    # "running" if any of the processes is running
    state = next(
        (s for s in ["running", "failed", "stopped"] if s in states), "finished"
    )
    done, total = (sum(s[key] for s in statuses) for key in ["done", "total"])
    end = now if state == "running" else max(s["updated"] for s in statuses)
    elapsed = end - min(s["started"] for s in statuses)

    # the slowest process determines the time
    left = [
        (now - s["started"]) / s["done"] * s["total"] - (now - s["started"])
        for s in statuses
        if s["state"] == "running" and s["done"] > 0
    ]
    tiles = [("Simulations", f"{done} / {total}"), ("Elapsed", _duration(elapsed))]
    if state == "running":
        known = len(left) == states.count("running")
        remaining = max(0, *left) if known else None
        text = "–" if remaining is None else f"~{_duration(remaining)}"
        tiles.append(("Remaining", text))
    tile_html = "".join(f"<div><span class='muted'>{k}</span><b>{v}</b></div>" for k, v in tiles)  # fmt: skip

    rows = ""
    for s in statuses:
        text = s["stage"] if s["state"] == "running" else f"{s['state']} {s['error']}"
        rows += (
            f"<tr><td>{_esc(s['label'])}</td><td>{_bar(s['done'], s['total'])}</td>"
            f"<td>{s['done']} / {s['total']}</td>"
            f"<td>{_STATES[s['state']]} {_esc(text)}</td></tr>"
        )
    content = f"""<h1>{_esc(name)}</h1><span>{_STATES[state]} {state}</span>
<span id="age" class="muted"></span>
<section><div class="tiles">{tile_html}</div>{_bar(done, total)}</section>
<section><table><tr><th>process</th><th></th><th>done</th><th>state</th></tr>
{rows}</table></section>
{body}"""
    args = [f"{name}: {done}/{total}", content, now, state == "running"]
    return f"show({', '.join(json.dumps(arg) for arg in args)});"


def _render_page(source: str, script: str) -> str:
    """The page with the initial contents, updated by loading the source."""
    js = _JS.replace("SOURCE", source).replace("INTERVAL", str(int(INTERVAL * 1000)))
    script = script.replace("</", "<\\/")  # not to close the script tag
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{_esc(source)}</title>
<meta name="viewport" content="width=device-width"><style>{_CSS}</style></head>
<body><main></main><script>{js}
{script}</script></body></html>"""


def _render_summary(df: pl.DataFrame, summary: pl.DataFrame) -> str:
    """Charts of the RMSE against the angle, and the table."""
    if "series" not in summary.columns:
        summary = summary.with_columns(series=increment_label())
    series = summary["series"].unique(maintain_order=True).to_list()
    seeds = df.group_by("angle").agg(pl.col("seed").n_unique()).sort("angle").rows()
    legend = "".join(
        f"<span><i style='background:var(--s{i % 4})'></i>{_esc(s)}</span>"
        for i, s in enumerate(series)
    )
    values = ["increment", "series", "error", "rmse", "ratio", "ci_low", "ci_high"]
    # the errors that are not RMSE, such as the fraction of the correct npf
    keys = [
        c
        for c in summary.columns
        if c not in ["angle", *values] and not summary[c].dtype.is_float()
        or c == "noise"
    ]  # fmt: skip
    out = ""
    for group_key, group in summary.group_by(keys, maintain_order=True):
        title = ", ".join(f"{k} = {v}" for k, v in zip(keys, group_key, strict=True))
        panels = "".join(
            _render_panel(name, sub, series, seeds)
            for (name,), sub in group.drop_nulls("error").group_by(
                ["error"], maintain_order=True
            )
        )
        out += (
            f"<section><h2>RMSE ({_esc(title)})</h2><div class='legend'>"
            f"<span class='muted'>bfactor_increment</span>{legend}</div>"
            f"<div class='panels'>{panels}</div></section>"
        )
    others = [c for c in summary.columns if c not in ["increment", "series", *keys]]
    columns = ["angle", *keys, "series", *[c for c in others if c != "angle"]]
    head = "".join(f"<th>{_esc(c)}</th>" for c in columns)
    body = "".join(
        f"<tr>{''.join(f'<td>{_format(v)}</td>' for v in row)}</tr>"
        for row in summary.select(columns).sort("angle", maintain_order=True).rows()
    )
    return (
        f"{out}<section><h2>Summary</h2><p class='muted'>ratio: RMSE divided by that "
        "without the weights, and its 95% confidence interval</p>"
        f"<table><tr>{head}</tr>{body}</table></section>"
    )


def _format(value) -> str:
    if value is None:
        return "–"
    return f"{value:.3g}" if isinstance(value, float) else _esc(value)


def _render_panel(
    name: str, df: pl.DataFrame, series: Sequence[str], seeds: list[tuple[float, int]]
) -> str:
    """Columns of an error, grouped by the angle."""
    width, height, left, top, bottom = 200, 170, 30, 28, 36
    y0 = height - bottom
    ymax = max(df["rmse"].fill_nan(None).max() or 0.0, 1e-6) * 1.05
    step = _nice_step(ymax / 5)
    scale = (y0 - top) / ymax
    svg = f"<text class='title' x='0' y='13'>{_esc(name)}</text>"
    for tick in np.arange(0, ymax, step):
        y = y0 - tick * scale
        svg += (
            f"<line x1='{left}' x2='{width}' y1='{y:.1f}' y2='{y:.1f}' stroke='var(--grid)'/>"
            f"<text x='{left - 5}' y='{y + 4:.1f}' text-anchor='end'>{tick:.3g}</text>"
        )
    slot = (width - left) / len(seeds)
    bar = min((slot * 0.8 - 2 * (len(series) - 1)) / len(series), 24)
    rmse = {(a, s): r for a, s, r in df.select("angle", "series", "rmse").rows()}
    for i, (angle, n) in enumerate(seeds):
        center = left + slot * (i + 0.5)
        svg += (
            f"<text x='{center:.1f}' y='{y0 + 15}' text-anchor='middle'>{angle:g}°</text>"
            f"<text x='{center:.1f}' y='{y0 + 29}' text-anchor='middle'>n={n}</text>"
        )
        x = center - (bar * len(series) + 2 * (len(series) - 1)) / 2
        for j, label in enumerate(series):
            value = rmse.get((angle, label))
            if value is not None and np.isfinite(value):
                x1, h = x + j * (bar + 2), value * scale
                r = min(4, h, bar / 2)
                svg += (
                    f"<path fill='var(--s{j % 4})' d='M{x1:.1f},{y0}v{r - h:.1f}q0,{-r:.1f} "
                    f"{r:.1f},{-r:.1f}h{bar - 2 * r:.1f}q{r:.1f},0 {r:.1f},{r:.1f}"
                    f"v{h - r:.1f}z'><title>{angle:g}°, {_esc(label)}: {value:.4f}"
                    "</title></path>"
                )
    return f"<svg viewBox='0 0 {width} {height}'>{svg}</svg>"


def _nice_step(value: float) -> float:
    base = 10 ** np.floor(np.log10(value))
    return float(next(m * base for m in [1, 2, 5, 10] if m * base >= value * 0.999))
