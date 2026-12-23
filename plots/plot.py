#!/usr/bin/env python3
"""Draw the scaling plots from results.csv as static SVG files.

Uses only the Python standard library (no matplotlib), so it runs on any lab
machine that has python3. run.sh calls it after every sweep.

Outputs (in --out, default plots/):
  speedup.svg     (a) strong-scaling speedup vs processes, with the ideal line
  efficiency.svg  (b) strong-scaling efficiency vs processes, with the ideal line
  scaling.svg     (c) strong vs weak scaling: parallel time and efficiency

Which rows are strong and which are weak is decided by size:
  strong rows: size == --strong-n
  weak rows:   size == --weak-n0 * procs
If results.csv has no matching rows, each SVG is a clearly marked placeholder.
No numbers are ever made up here: every plotted point is a row of results.csv.
"""

import argparse
import csv
import math
import os
import sys
from xml.sax.saxutils import escape

# Colours: the validated categorical order (blue, orange, aqua) on a white
# surface, text in text inks, gridlines one step off the surface.
SURFACE = "#ffffff"
TEXT_1 = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
AXIS = "#bdbdbd"
SERIES = ["#257de0", "#f47230", "#00b894"]
FONT = "Segoe UI, Helvetica, Arial, sans-serif"

W, H = 680, 440                      # one chart
MARGIN = dict(left=64, right=118, top=74, bottom=78)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def read_rows(path):
    """@brief Read results.csv into a list of dicts with numeric fields.
    @param path CSV path.
    @return list of rows; rows that do not parse are skipped with a warning."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        for i, r in enumerate(reader, start=2):
            try:
                rows.append(dict(
                    size=int(r["size"]), procs=int(r["procs"]),
                    machines=int(r["machines"]),
                    time_serial=float(r["time_serial"]),
                    time_parallel=float(r["time_parallel"]),
                    speedup=float(r["speedup"]),
                    efficiency=float(r["efficiency"])))
            except (KeyError, ValueError, TypeError):
                print(f"plot.py: skipping malformed line {i} of {path}",
                      file=sys.stderr)
    return rows


def latest_by_key(rows):
    """@brief Keep the last row for each (size, procs, machines).
    @param rows parsed rows, oldest first.
    @return dict keyed by (size, procs, machines).
    Why: re-running the sweep appends new rows; the newest measurement wins."""
    out = {}
    for r in rows:
        out[(r["size"], r["procs"], r["machines"])] = r
    return out


def series_by_machines(rows):
    """@brief Group rows into one series per machine count, sorted by procs.
    @param rows rows of one experiment (strong or weak).
    @return list of (machines, [rows]) sorted by machine count."""
    groups = {}
    for r in rows:
        groups.setdefault(r["machines"], []).append(r)
    return [(m, sorted(v, key=lambda r: r["procs"]))
            for m, v in sorted(groups.items())]


def machines_label(m):
    """@brief Series name for a machine count."""
    return "1 machine" if m == 1 else f"{m} machines"


# --------------------------------------------------------------------------
# SVG helpers
# --------------------------------------------------------------------------

def fmt_num(v):
    """@brief Clean tick label: integers in full, else up to 3 significant digits."""
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v)):,}"
    if abs(v) >= 10:
        return f"{v:.0f}"
    if abs(v) >= 1:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".")


def nice_ticks(lo, hi, target=5):
    """@brief Round tick values covering [lo, hi].
    @return (ticks, new_lo, new_hi)."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    start = math.floor(lo / step) * step
    end = math.ceil(hi / step - 1e-9) * step
    n = int(round((end - start) / step))
    return [start + i * step for i in range(n + 1)], start, end


def text(x, y, s, size=12, fill=TEXT_1, anchor="start", weight="normal",
         baseline="auto"):
    """@brief One SVG <text> element in a text ink."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" '
            f'dominant-baseline="{baseline}">{escape(s)}</text>')


class Panel:
    """A plot area with linear axes: processes on x, a metric on y."""

    def __init__(self, x0, y0, w, h, procs, y_lo, y_hi):
        """@brief Set up scales.
        @param x0,y0,w,h plot rectangle in SVG units.
        @param procs process counts shown as x ticks.
        @param y_lo,y_hi data range on the y-axis (rounded outward)."""
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.procs = sorted(set(procs)) or [1]
        self.yt, self.ylo, self.yhi = nice_ticks(y_lo, y_hi)
        lo, hi = self.procs[0], max(self.procs[-1], self.procs[0] + 1)
        # Linear p axis, so the ideal speedup line is straight; pad a little
        # on each side so end markers do not sit on the frame.
        pad = 0.05 * (hi - lo)
        self.lmin, self.lmax = lo - pad, hi + pad

    def x(self, p):
        """@brief Map a process count to an SVG x."""
        return self.x0 + (p - self.lmin) / (self.lmax - self.lmin) * self.w

    def y(self, v):
        """@brief Map a y value to an SVG y."""
        return self.y0 + self.h - (v - self.ylo) / (self.yhi - self.ylo) * self.h

    def axes(self, y_title):
        """@brief Gridlines, tick labels and axis titles (recessive)."""
        out = []
        for t in self.yt:
            yy = self.y(t)
            out.append(f'<line x1="{self.x0}" y1="{yy:.1f}" x2="{self.x0 + self.w}" '
                       f'y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            out.append(text(self.x0 - 8, yy, fmt_num(t), 11, TEXT_2, "end",
                            baseline="middle"))
        base = self.y0 + self.h
        out.append(f'<line x1="{self.x0}" y1="{base}" x2="{self.x0 + self.w}" '
                   f'y2="{base}" stroke="{AXIS}" stroke-width="1"/>')
        for p in self.procs:
            out.append(text(self.x(p), base + 18, str(p), 11, TEXT_2, "middle"))
        out.append(text(self.x0 + self.w / 2, base + 40, "Processes (p)", 12,
                        TEXT_2, "middle"))
        cx, cy = self.x0 - 46, self.y0 + self.h / 2
        out.append(f'<text x="{cx}" y="{cy}" font-size="12" fill="{TEXT_2}" '
                   f'text-anchor="middle" transform="rotate(-90 {cx} {cy})">'
                   f'{escape(y_title)}</text>')
        return out

    def ref_line(self, pts, label):
        """@brief Dashed reference line (e.g. ideal) in the secondary text ink,
        named at its right end."""
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.x(p):.1f},{self.y(v):.1f}"
                     for i, (p, v) in enumerate(pts))
        p, v = pts[-1]
        return [f'<path d="{d}" fill="none" stroke="{TEXT_2}" stroke-width="1.5" '
                f'stroke-dasharray="6 4"/>'], (self.y(v), label)

    def line(self, pts, color):
        """@brief A 2px data line with 9px markers ringed by the surface."""
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.x(p):.1f},{self.y(v):.1f}"
                     for i, (p, v) in enumerate(pts))
        out = [f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" '
               f'stroke-linejoin="round"/>']
        for p, v in pts:
            out.append(f'<circle cx="{self.x(p):.1f}" cy="{self.y(v):.1f}" r="4.5" '
                       f'fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
        return out

    def end_labels(self, labels):
        """@brief Direct labels at the right edge, nudged apart so they never
        overlap; each label is text ink, its line carries the colour.
        @param labels list of (y, text)."""
        out = []
        placed = []
        for yy, s in sorted(labels):
            if placed and yy - placed[-1] < 15:
                yy = placed[-1] + 15
            placed.append(yy)
            out.append(text(self.x0 + self.w + 8, yy, s, 11, TEXT_1,
                            baseline="middle"))
        return out


def legend(x, y, entries):
    """@brief Legend row: a short line-key with marker, then the name in text ink.
    @param entries list of (label, colour or None for the dashed reference)."""
    out = []
    for label, color in entries:
        if color is None:
            out.append(f'<line x1="{x}" y1="{y}" x2="{x + 22}" y2="{y}" '
                       f'stroke="{TEXT_2}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        else:
            out.append(f'<line x1="{x}" y1="{y}" x2="{x + 22}" y2="{y}" '
                       f'stroke="{color}" stroke-width="2"/>')
            out.append(f'<circle cx="{x + 11}" cy="{y}" r="4.5" fill="{color}" '
                       f'stroke="{SURFACE}" stroke-width="2"/>')
        out.append(text(x + 28, y, label, 12, TEXT_1, baseline="middle"))
        x += 28 + 7.2 * len(label) + 22
    return out


def svg_doc(w, h, title, subtitle, body, note):
    """@brief Wrap chart elements in a standalone SVG document."""
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
             f'width="{w}" height="{h}" font-family="{FONT}">',
             f'<title>{escape(title)}</title>',
             f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>',
             text(16, 26, title, 15, TEXT_1, weight="600"),
             text(16, 45, subtitle, 12, TEXT_2)]
    parts += body
    if note:
        parts.append(text(16, h - 10, note, 10, TEXT_2))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def placeholder(path, title, what):
    """@brief Write a clearly marked placeholder chart (no data plotted)."""
    body = [f'<rect x="40" y="70" width="{W - 80}" height="{H - 130}" fill="none" '
            f'stroke="{AXIS}" stroke-width="1"/>',
            text(W / 2, H / 2 - 12, "PLACEHOLDER: no measured data", 18, TEXT_1,
                 "middle", "600"),
            text(W / 2, H / 2 + 14, f"results.csv has no {what} rows yet.",
                 13, TEXT_2, "middle"),
            text(W / 2, H / 2 + 34, "Run ./run.sh on a machine with MPI to measure them.",
                 13, TEXT_2, "middle")]
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg_doc(W, H, title, "Nothing in this figure is a measurement.",
                        body, ""))


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def chart_vs_procs(path, title, subtitle, series, key, y_title, ideal, note):
    """@brief Line chart of one metric vs processes, one line per machine count.
    @param series list of (machines, rows).
    @param key row field to plot (speedup or efficiency).
    @param ideal function p -> ideal value, drawn as a dashed reference."""
    procs = sorted({r["procs"] for _, rows in series for r in rows})
    vals = [r[key] for _, rows in series for r in rows] + [ideal(p) for p in procs]
    x0, y0 = MARGIN["left"], MARGIN["top"]
    pw = W - MARGIN["left"] - MARGIN["right"]
    ph = H - MARGIN["top"] - MARGIN["bottom"]
    panel = Panel(x0, y0, pw, ph, procs, 0.0, max(vals) * 1.05)
    body = panel.axes(y_title)
    ref, ref_label = panel.ref_line([(p, ideal(p)) for p in procs],
                                    f"ideal ({fmt_num(ideal(procs[-1]))})")
    body += ref
    labels = [ref_label]
    entries = []
    for i, (m, rows) in enumerate(series[:len(SERIES)]):
        pts = [(r["procs"], r[key]) for r in rows]
        body += panel.line(pts, SERIES[i])
        last_p, last_v = pts[-1]
        labels.append((panel.y(last_v), f"{machines_label(m)} ({fmt_num(last_v)})"))
        entries.append((machines_label(m), SERIES[i]))
    entries.append(("ideal", None))
    body += panel.end_labels(labels)
    body += legend(x0, 60, entries)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg_doc(W, H, title, subtitle, body, note))


def chart_strong_vs_weak(path, strong, weak, strong_n, weak_n0, note):
    """@brief Two small multiples: parallel time vs p, and efficiency vs p,
    each with a strong-scaling line and a weak-scaling line.
    Why two panels: time (seconds) and efficiency (ratio) have different
    units; one shared axis each avoids a dual-axis chart.
    Weak efficiency = T(n0, 1 proc) / T(n0*p, p procs); ideal is 1."""
    w, h = 900, 450
    gap = 120
    x0, y0 = 66, 78
    pw = (w - x0 - 110 - gap) / 2
    ph = h - y0 - 78
    procs = sorted({r["procs"] for r in strong + weak})
    body = []

    # Strong efficiency uses the row's own serial baseline; weak efficiency
    # uses the 1-process weak run at size n0.
    s_pts_t = [(r["procs"], r["time_parallel"]) for r in strong]
    w_pts_t = [(r["procs"], r["time_parallel"]) for r in weak]
    s_pts_e = [(r["procs"], r["efficiency"]) for r in strong]
    base = next((r["time_parallel"] for r in weak if r["procs"] == 1), None)
    w_pts_e = ([(r["procs"], base / r["time_parallel"]) for r in weak]
               if base else [])

    # Left panel: time.
    tvals = [v for _, v in s_pts_t + w_pts_t]
    left = Panel(x0, y0, pw, ph, procs, 0.0, max(tvals) * 1.05)
    body += left.axes("Parallel time (s)")
    body.append(text(x0, y0 - 10, "Time per run", 12, TEXT_1, weight="600"))
    lab = []
    if s_pts_t:
        body += left.line(s_pts_t, SERIES[0])
        lab.append((left.y(s_pts_t[-1][1]), "strong"))
    if w_pts_t:
        body += left.line(w_pts_t, SERIES[1])
        lab.append((left.y(w_pts_t[-1][1]), "weak"))
    body += left.end_labels(lab)

    # Right panel: efficiency.
    evals = [v for _, v in s_pts_e + w_pts_e] + [1.0]
    rx = x0 + pw + gap
    right = Panel(rx, y0, pw, ph, procs, 0.0, max(evals) * 1.05)
    body += right.axes("Efficiency")
    body.append(text(rx, y0 - 10, "Efficiency (ideal = 1)", 12, TEXT_1, weight="600"))
    ref, ref_lab = right.ref_line([(p, 1.0) for p in procs], "ideal")
    body += ref
    lab = [ref_lab]
    if s_pts_e:
        body += right.line(s_pts_e, SERIES[0])
        lab.append((right.y(s_pts_e[-1][1]), f"strong ({fmt_num(s_pts_e[-1][1])})"))
    if w_pts_e:
        body += right.line(w_pts_e, SERIES[1])
        lab.append((right.y(w_pts_e[-1][1]), f"weak ({fmt_num(w_pts_e[-1][1])})"))
    body += right.end_labels(lab)

    body += legend(x0 + 330, 26, [(f"strong: N = {strong_n:,}", SERIES[0]),
                                  (f"weak: N = {weak_n0:,} x p", SERIES[1]),
                                  ("ideal", None)])
    sub = "Single-machine runs; same iteration count for every size"
    svg = svg_doc(w, h, "(c) Strong vs weak scaling", sub, body, note)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    """@brief Parse arguments, select strong/weak rows and write the three SVGs.
    @return process exit code."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--out", default="plots")
    ap.add_argument("--strong-n", type=int, default=3000000)
    ap.add_argument("--weak-n0", type=int, default=500000)
    ap.add_argument("--note", default="",
                    help="footnote printed on every chart (e.g. oversubscription)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = list(latest_by_key(read_rows(a.csv)).values())
    strong = [r for r in rows if r["size"] == a.strong_n]
    weak = [r for r in rows
            if r["size"] == a.weak_n0 * r["procs"] and r["machines"] == 1]
    if a.strong_n % a.weak_n0 == 0 and any(r in weak for r in strong):
        print("plot.py: warning: some rows match both strong and weak sizes",
              file=sys.stderr)

    note = f"Source: {os.path.basename(a.csv)} (median of repeated runs)"
    if a.note:
        note += ". " + a.note
    s_series = series_by_machines(strong)
    if len(s_series) > len(SERIES):
        print(f"plot.py: only the first {len(SERIES)} machine counts are drawn",
              file=sys.stderr)

    sp = os.path.join(a.out, "speedup.svg")
    ef = os.path.join(a.out, "efficiency.svg")
    sc = os.path.join(a.out, "scaling.svg")
    sub = f"Strong scaling, fixed N = {a.strong_n:,} vertices"
    if s_series:
        chart_vs_procs(sp, "(a) Speedup vs processes", sub, s_series, "speedup",
                       "Speedup (T_serial / T_parallel)", lambda p: float(p), note)
        chart_vs_procs(ef, "(b) Efficiency vs processes", sub, s_series,
                       "efficiency", "Efficiency (speedup / p)", lambda p: 1.0, note)
    else:
        placeholder(sp, "(a) Speedup vs processes", f"strong-scaling (size {a.strong_n:,})")
        placeholder(ef, "(b) Efficiency vs processes", f"strong-scaling (size {a.strong_n:,})")
    s1 = [r for r in strong if r["machines"] == 1]
    if s1 and weak:
        chart_strong_vs_weak(sc, sorted(s1, key=lambda r: r["procs"]),
                             sorted(weak, key=lambda r: r["procs"]),
                             a.strong_n, a.weak_n0, note)
    else:
        placeholder(sc, "(c) Strong vs weak scaling", "strong and weak-scaling")
    print(f"plot.py: wrote {sp}, {ef}, {sc} "
          f"({len(strong)} strong rows, {len(weak)} weak rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
