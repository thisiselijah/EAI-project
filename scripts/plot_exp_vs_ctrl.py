"""
Experiment-vs-control figures for REPORT-nas.md (§7, §11, §12), SVG with the stdlib only, same style as
scripts/plot_proxy_vs_full.py (figs a–c).

  fig d  figures/exp_vs_ctrl_accuracy.svg  claim 1: NAS subnets vs official / random subnets, 3 seeds each,
                                           with SLDA and the unconstrained S-l6 / B-l6 as reference lines
  fig e  figures/exp_vs_ctrl_paired.svg    claim 1: same-seed differences (pp) against T-l11 and rand1-S-l11
  fig f  figures/fixed_backbone_vs_nas.svg claim 2: official T / S / B at ℓ 6 / 9 / 11 (fixed backbone) vs the
                                           jointly searched NAS front, feasible (≤ 60 s, ≤ 1 GiB) or not
  fig g  figures/learn_mode_ablation.svg   claim 4: old Learn mode (batch 128) vs new (batch 64 + FP16 buffer
                                           + no concat), 8 subnets

Data:
  d, e: full test set (44,972 images), src.seeds --full-test --slda S, Nano5 job 531400
        (output/seeds_nano5/summary_20261216-003148-fulltest.json); S-l6 / B-l6 reference lines: reduced test, 1 seed
  f:    reduced test set (2,249 images): Nano5 job 524916 (official, 1 seed) + 3-seed means of the NAS front
        (summary_20261215-034503.json), so the official lines and the NAS points use the same test set
  g:    reduced test set, Mac, 1 seed, output/cl/item12/ (REPORT §7)

  python3 scripts/plot_exp_vs_ctrl.py          # writes the SVGs and PNGs (PNG via headless Chrome, 2x)
"""

import os
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_proxy_vs_full import COLOR, FONT, GRID, INK, INK2, ROWS, SEEDS, SURF, SUPERNET, T_LIMIT, marker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BY_NAME = {r[0]: r for r in ROWS}

# full test set, seeds 0 / 1 / 2 (Nano5 job 531400)
SEEDS_FULL = {
    "nas-p0-l11": (77.36, 76.03, 77.63), "nas-p2-l11": (80.41, 80.26, 80.09), "nas-p12-l10": (81.54, 81.55, 81.15),
    "T-l11": (76.37, 76.69, 76.86), "rand1-S-l11": (80.65, 80.81, 79.10),
}
SLDA_S = 77.6  # SLDA on the whole frozen official S, full test set (deterministic, same for every seed)
UPPER = [("S-l6", 84.3, "190 s, 1745 MiB"), ("B-l6", 86.0, "408 s, 2738 MiB")]  # unconstrained, 1 seed

# fig g: (name, supernet, kind, final % batch 128, final % new Learn mode), Mac, 1 seed
ABLATION = [
    ("S-l6", "S", "official", 85.7, 84.9), ("S-l9", "S", "official", 82.2, 82.7),
    ("rand1-S-l11", "S", "random", 80.2, 80.8), ("S-l11", "S", "official", 79.6, 80.3),
    ("T-l9", "T", "official", 78.8, 78.2), ("T-l11", "T", "official", 77.5, 77.1),
    ("rand0-T-l11", "T", "random", 77.1, 76.6), ("T-l6", "T", "official", 77.8, 75.5),
]


def text(x, y, s, size=12, fill=INK, anchor="start", weight=None, extra=""):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}{extra}>{s}</text>'


class Canvas:
    """linear x / y plot area inside a W×H canvas with margins (l, r, t, b)"""

    def __init__(self, w, h, l, r, t, b, x0, x1, y0, y1):
        self.w, self.h, self.l, self.r, self.t, self.b = w, h, l, r, t, b
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def sx(self, v):
        return self.l + (v - self.x0) / (self.x1 - self.x0) * (self.w - self.l - self.r)

    def sy(self, v):
        return self.h - self.b - (v - self.y0) / (self.y1 - self.y0) * (self.h - self.t - self.b)

    def open(self):
        return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" {FONT}>', f'<rect width="{self.w}" height="{self.h}" fill="{SURF}"/>']

    def frame(self):
        return (f'<rect x="{self.l}" y="{self.t}" width="{self.w - self.l - self.r}" '
                f'height="{self.h - self.t - self.b}" fill="none" stroke="{INK2}"/>')

    def xgrid(self, ticks, fmt=str, label=None):
        out = []
        for v in ticks:
            out.append(f'<line x1="{self.sx(v):.1f}" y1="{self.t}" x2="{self.sx(v):.1f}" y2="{self.h - self.b}" '
                       f'stroke="{GRID}"/>')
            out.append(text(self.sx(v), self.h - self.b + 18, fmt(v), 12, INK2, "middle"))
        if label:
            out.append(text((self.l + self.w - self.r) / 2, self.h - self.b + 40, label, 13.5, INK, "middle"))
        return out

    def ygrid(self, ticks, label=None):
        out = []
        for v in ticks:
            out.append(f'<line x1="{self.l}" y1="{self.sy(v):.1f}" x2="{self.w - self.r}" y2="{self.sy(v):.1f}" '
                       f'stroke="{GRID}"/>')
            out.append(text(self.l - 8, self.sy(v) + 4, v, 12, INK2, "end"))
        if label:
            cy = (self.t + self.h - self.b) / 2
            out.append(text(18, cy, label, 13.5, INK, "middle", extra=f' transform="rotate(-90 18 {cy:.1f})"'))
        return out


def seed_dot(x, y, c):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{c}" fill-opacity="0.45" stroke="none"/>'


def legend(x, y, entries, width):
    out = [f'<rect x="{x}" y="{y}" width="{width}" height="{20 * len(entries) + 10}" fill="{SURF}" stroke="{GRID}"/>']
    for i, (kind, c, label) in enumerate(entries):
        yy = y + 20 + 20 * i
        if kind == "seed":
            out.append(seed_dot(x + 15, yy - 4, c))
        elif kind == "dash":
            out.append(f'<line x1="{x + 6}" y1="{yy - 4}" x2="{x + 24}" y2="{yy - 4}" stroke="{INK2}" '
                       f'stroke-width="1.5" stroke-dasharray="5 4"/>')
        elif kind == "hollow":
            out.append(f'<circle cx="{x + 15}" cy="{yy - 4}" r="5" fill="{SURF}" stroke="{c}" stroke-width="2"/>')
        elif kind == "arrow":
            out.append(f'<line x1="{x + 6}" y1="{yy - 4}" x2="{x + 24}" y2="{yy - 4}" stroke="{c}" stroke-width="2"/>')
        else:
            out.append(marker(kind, x + 15, yy - 4, c))
        out.append(text(x + 32, yy, label, 11.5))
    return out


def legend_row(x, y, entries, gap=18):
    """one-line legend; entry width from the label length"""
    out = []
    for kind, c, label in entries:
        if kind == "seed":
            out.append(seed_dot(x + 9, y - 4, c))
        elif kind == "dash":
            out.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" stroke="{INK2}" stroke-width="1.5" '
                       f'stroke-dasharray="5 4"/>')
        elif kind == "hollow":
            out.append(f'<circle cx="{x + 9}" cy="{y - 4}" r="5" fill="{SURF}" stroke="{c}" stroke-width="2"/>')
        elif kind == "arrow":
            out.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" stroke="{c}" stroke-width="2"/>')
        else:
            out.append(marker(kind, x + 9, y - 4, c))
        out.append(text(x + 24, y, label, 11.5))
        x += 24 + 6.2 * len(label) + gap
    return out


# ---------------------------------------------------------------- fig d
FIG_D = [  # (name, label, supernet, kind, group)
    ("nas-p12-l10", "nas-p12-l10  S e320", "S", "nas", "exp"),
    ("nas-p2-l11", "nas-p2-l11  S e320", "S", "nas", "exp"),
    ("nas-p0-l11", "nas-p0-l11  T e192", "T", "nas", "exp"),
    ("rand1-S-l11", "rand1-S-l11  random S", "S", "random", "ctrl"),
    ("T-l11", "T-l11  official T", "T", "official", "ctrl"),
]


def fig_accuracy():
    cv = Canvas(700, 430, 190, 128, 46, 88, 75, 87, 0, len(FIG_D))
    out = cv.open() + cv.xgrid(range(75, 88, 1), label="Final accuracy (%), full test set, seeds 0 / 1 / 2")
    row_y = {n: cv.t + 34 + i * 54 + (14 if g == "ctrl" else 0) for i, (n, _, _, _, g) in enumerate(FIG_D)}
    # group bands
    ys = [row_y[n] for n, *_ in FIG_D]
    out.append(text(14, cv.t - 18, "Experiment group (NAS, ≤ 60 s, ≤ 1 GiB)", 12.5, INK, weight="600"))
    sep = (ys[2] + ys[3]) / 2
    out.append(f'<line x1="10" y1="{sep:.1f}" x2="{cv.w - cv.r}" y2="{sep:.1f}" stroke="{INK2}" stroke-dasharray="2 3"/>')
    out.append(text(14, sep + 15, "Control group (same limits)", 12.5, INK, weight="600"))
    # reference lines
    refs = [(SLDA_S, "SLDA-S", "no on-device training"), *[(v, n, "unconstrained, " + d) for n, v, d in UPPER]]
    for v, name, note in refs:
        x = cv.sx(v)
        out.append(f'<line x1="{x:.1f}" y1="{cv.t}" x2="{x:.1f}" y2="{cv.h - cv.b}" stroke="{INK2}" '
                   f'stroke-width="1.5" stroke-dasharray="5 4"/>')
        out.append(text(x + 4, cv.t + 12, name, 11.5, INK, weight="600"))
        out.append(text(x + 4, cv.t + 26, f"{v:.1f}", 11, INK2))
    for name, label, sn, kind, _ in FIG_D:
        y, xs = row_y[name], SEEDS_FULL[name]
        m = statistics.mean(xs)
        out.append(f'<line x1="{cv.sx(min(xs)):.1f}" y1="{y}" x2="{cv.sx(max(xs)):.1f}" y2="{y}" stroke="{COLOR[sn]}" '
                   f'stroke-width="2"/>')
        out += [seed_dot(cv.sx(v), y, COLOR[sn]) for v in xs]
        out.append(marker(kind, cv.sx(m), y, COLOR[sn]))
        out.append(text(cv.l - 10, y + 4, label, 12, INK, "end"))
        t = BY_NAME[name][5] if name in BY_NAME else None
        sd = statistics.stdev(xs)
        out.append(text(cv.w - cv.r + 8, y - 2, f"{m:.1f} ± {sd:.1f}", 12, INK, weight="600"))
        out.append(text(cv.w - cv.r + 8, y + 13, f"T_learn {t:.0f} s", 11, INK2))
    out.append(cv.frame())
    out += legend_row(cv.l, cv.h - 26, [
        ("nas", INK2, "NAS subnet (mean)"), ("official", INK2, "official (mean)"),
        ("hollow", INK2, "random (mean)"), ("seed", INK2, "single seed")])
    return out


# ---------------------------------------------------------------- fig e
FIG_E = [("nas-p12-l10", "T-l11"), ("nas-p2-l11", "T-l11"), ("nas-p0-l11", "T-l11"), ("rand1-S-l11", "T-l11"),
         ("nas-p12-l10", "rand1-S-l11"), ("nas-p2-l11", "rand1-S-l11")]


def fig_paired():
    cv = Canvas(700, 450, 190, 120, 40, 88, -2, 6, 0, len(FIG_E))
    out = cv.open() + cv.xgrid(range(-2, 7), lambda v: f"{v:+d}" if v else "0",
                               "Same-seed difference in final accuracy (pp), full test set, seeds 0 / 1 / 2")
    out.append(f'<line x1="{cv.sx(0):.1f}" y1="{cv.t}" x2="{cv.sx(0):.1f}" y2="{cv.h - cv.b}" stroke="{INK}" '
               f'stroke-width="1.5"/>')
    out.append(text(14, cv.t - 16, "vs official T-l11", 12.5, INK, weight="600"))
    for i, (a, b) in enumerate(FIG_E):
        y = cv.t + 30 + i * 46 + (20 if b == "rand1-S-l11" else 0)
        if i == 4:
            sep = y - 33
            out.append(f'<line x1="10" y1="{sep:.1f}" x2="{cv.w - cv.r}" y2="{sep:.1f}" stroke="{INK2}" '
                       f'stroke-dasharray="2 3"/>')
            out.append(text(14, sep + 15, "vs random rand1-S-l11", 12.5, INK, weight="600"))
        d = [x - y0 for x, y0 in zip(SEEDS_FULL[a], SEEDS_FULL[b])]
        m, sd = statistics.mean(d), statistics.stdev(d)
        sn = BY_NAME[a][1]
        kind = "random" if a.startswith("rand") else "nas"
        out.append(f'<line x1="{cv.sx(m - sd):.1f}" y1="{y}" x2="{cv.sx(m + sd):.1f}" y2="{y}" stroke="{COLOR[sn]}" '
                   f'stroke-width="2"/>')
        out += [seed_dot(cv.sx(v), y, COLOR[sn]) for v in d]
        out.append(marker(kind, cv.sx(m), y, COLOR[sn]))
        out.append(text(cv.l - 10, y + 4, f"{a} − {b}", 12, INK, "end"))
        wins = sum(v > 0 for v in d)
        out.append(text(cv.w - cv.r + 8, y - 2, f"{m:+.1f} ± {sd:.1f}", 12, INK, weight="600"))
        out.append(text(cv.w - cv.r + 8, y + 13, f"{wins}/3 seeds better", 11, INK2))
    out.append(cv.frame())
    out += legend_row(cv.l, cv.h - 26, [
        ("nas", INK2, "NAS subnet (mean)"), ("hollow", INK2, "random (mean)"),
        ("arrow", INK2, "± 1 SD"), ("seed", INK2, "single seed")])
    return out


# ---------------------------------------------------------------- fig f
NAS_FRONT = ["nas-p0-l11", "nas-p2-l11", "nas-p12-l10"]


def feasible(r):
    return r[5] <= T_LIMIT and r[6] <= 1024


def fig_fixed_backbone():
    cv = Canvas(740, 470, 64, 270, 30, 62, 5.5, 11.5, 74, 88)
    out = cv.open() + cv.xgrid([6, 7, 8, 9, 10, 11], label="Cut point ℓ (blocks 1..ℓ frozen)")
    out += cv.ygrid(range(74, 89, 2), "Final accuracy (%), reduced test set")
    for sn in "BST":
        pts = [BY_NAME[f"{sn}-l{c}"] for c in (6, 9, 11)]
        path = " ".join(f"{'M' if i == 0 else 'L'}{cv.sx(c):.1f},{cv.sy(r[4]):.1f}"
                        for i, (c, r) in enumerate(zip((6, 9, 11), pts)))
        out.append(f'<path d="{path}" fill="none" stroke="{COLOR[sn]}" stroke-width="2"/>')
        for c, r in zip((6, 9, 11), pts):
            x, y = cv.sx(c), cv.sy(r[4])
            if feasible(r):
                out.append(marker("official", x, y, COLOR[sn]))
            else:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{SURF}" stroke="{COLOR[sn]}" stroke-width="2"/>')
        dy = 24 if sn == "T" else -10  # T's line rises to the right, so its label goes below
        out.append(text(cv.sx(6) + 10, cv.sy(pts[0][4]) + dy, SUPERNET[sn], 11.5, INK, weight="600"))
    for n in NAS_FRONT:
        r = BY_NAME[n]
        cut = 10 if n == "nas-p12-l10" else 11
        x, y = cv.sx(cut + 0.12), cv.sy(statistics.mean(SEEDS[n]))
        out.append(marker("nas", x, y, COLOR[r[1]]))
        if n == "nas-p12-l10":   # left of the point, so the label stays inside the frame
            out.append(text(x - 13, y + 24, f"{n} {statistics.mean(SEEDS[n]):.1f}", 11.5, INK, "end", weight="600"))
        else:
            out.append(text(x + 11, y + 4, f"{n} {statistics.mean(SEEDS[n]):.1f}", 11.5, INK, weight="600"))
    best = BY_NAME["T-l11"]
    out.append(text(cv.sx(11) + 11, cv.sy(best[4]) + 16, "best feasible official", 11, INK2))
    out.append(cv.frame())
    out += legend(cv.w - cv.r + 100, cv.t + 4, [
        ("official", INK2, "official, feasible"), ("hollow", INK2, "official, infeasible"),
        ("nas", INK2, "NAS, 3-seed mean")], 162)
    notes = [f"{n}: {BY_NAME[n][5]:.0f} s, {BY_NAME[n][6]} MiB" for n in ("T-l6", "T-l9", "T-l11", "S-l11")]
    for i, s in enumerate(["Feasible = ≤ 60 s and ≤ 1 GiB", "T_learn, memory (Pi LUT):", *notes,
                           "S-l6, S-l9, all B: over both"]):
        out.append(text(cv.w - cv.r + 102, cv.t + 110 + 17 * i, s, 11, INK if i < 2 else INK2, weight="600" if i < 2 else None))
    return out


# ---------------------------------------------------------------- fig g
def fig_ablation():
    cv = Canvas(640, 450, 120, 120, 40, 88, 74, 87, 0, len(ABLATION))
    out = cv.open() + cv.xgrid(range(74, 88, 1), label="Full NICv2-391 final accuracy (%), 1 seed, Mac")
    for i, (name, sn, kind, old, new) in enumerate(ABLATION):
        y = cv.t + 24 + i * 38
        out.append(f'<line x1="{cv.sx(old):.1f}" y1="{y}" x2="{cv.sx(new):.1f}" y2="{y}" stroke="{GRID}" '
                   f'stroke-width="5" stroke-linecap="round"/>')
        out.append(f'<circle cx="{cv.sx(old):.1f}" cy="{y}" r="5" fill="{SURF}" stroke="{INK2}" stroke-width="2"/>')
        out.append(marker(kind if kind != "random" else "official", cv.sx(new), y, COLOR[sn]))
        out.append(text(cv.l - 10, y + 4, name, 12, INK, "end"))
        out.append(text(cv.w - cv.r + 8, y + 4, f"{new - old:+.1f} pp", 12, INK, weight="600" if abs(new - old) > 1 else None))
    diffs = [n - o for *_, o, n in ABLATION]
    out.append(text(cv.w - cv.r + 8, cv.t - 14, f"mean {statistics.mean(diffs):+.2f} pp", 12, INK, weight="600"))
    out.append(cv.frame())
    out += legend_row(cv.l, cv.h - 26, [
        ("hollow", INK2, "old: batch 128, FP32 buffer"), ("official", INK2, "new: batch 64, FP16 buffer, no concat")])
    return out


def main():
    figs = [("exp_vs_ctrl_accuracy", fig_accuracy()), ("exp_vs_ctrl_paired", fig_paired()),
            ("fixed_backbone_vs_nas", fig_fixed_backbone()), ("learn_mode_ablation", fig_ablation())]
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    chrome = CHROME if os.path.exists(CHROME) else shutil.which("google-chrome") or shutil.which("chromium")
    for name, out in figs:
        svg = os.path.join(ROOT, "figures", name + ".svg")
        with open(svg, "w") as fh:
            fh.write("\n".join(out + ["</svg>"]))
        w, h = (int(v) for v in out[0].split('width="')[1].split('"')[0:1] + out[0].split('height="')[1].split('"')[0:1])
        if chrome:
            png = os.path.join(ROOT, "figures", name + ".png")
            subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            "--force-device-scale-factor=3", f"--window-size={w},{h}", f"--screenshot={png}",
                            "file://" + svg], check=True, capture_output=True, timeout=60)
        print("wrote", svg, "(+ png)" if chrome else "")


if __name__ == "__main__":
    main()
