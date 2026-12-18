"""
Paper figures for the proxy and the NAS results (REPORT-nas.md §5, §11), SVG with the stdlib only.

  fig a  figures/proxy_validation.svg      11 validation subnets: proxy vs full NICv2-391 accuracy, τ / ρ, linear fit
  fig b  figures/proxy_selection_bias.svg  NAS-selected subnets fall below that fit (selection bias)
  fig c  figures/nas_accuracy_vs_time.svg  full accuracy vs Pi learn time; the 60 s limit and the NAS front

Data (Nano5 H100, Learn mode, lr 0.01, 1 seed):
  validation: job 524916; NAS trial: output/nas_nano5/20261212-013551.json (+ its validation);
  official search + stage-2 rerank: output/nas_acc/20261214-013959.json, output/proxy/validation_20261215-020129.json.
  T_learn / memory: src.nas.AnalyticCost with the Pi block LUT (output/block_lut/caatlab_20261212-172306.csv).
  Fig c also shows, for 5 subnets, the range of the final accuracy over seeds 0 / 1 / 2
  (src.seeds, output/seeds_nano5/summary_20261215-034503.json); every marker is still seed 0.

  python3 scripts/plot_proxy_vs_full.py
  for f in proxy_validation proxy_selection_bias nas_accuracy_vs_time; do   # macOS: PNG via QuickLook (square, 4x)
    qlmanage -t -s 2240 -o figures figures/$f.svg && mv figures/$f.svg.png figures/$f.png; done
"""

import math
import os

# (name, supernet, kind, proxy %, full final %, T_learn s, memory MiB)
# kind: official / random = the 11 validation subnets; trial = NAS trial picks; nas = official search, stage 2
ROWS = [
    ("T-l6", "T", "official", 57.7, 75.1, 63.8, 983), ("T-l9", "T", "official", 62.3, 76.7, 38.2, 751),
    ("T-l11", "T", "official", 62.2, 77.1, 20.0, 590),
    ("S-l6", "S", "official", 71.3, 84.3, 190.2, 1745), ("S-l9", "S", "official", 67.8, 83.1, 115.6, 1262),
    ("S-l11", "S", "official", 64.7, 80.4, 60.3, 916),
    ("B-l6", "B", "official", 71.4, 86.0, 407.5, 2738), ("B-l9", "B", "official", 65.9, 84.7, 261.7, 2005),
    ("B-l11", "B", "official", 66.9, 84.2, 164.6, 1514),
    ("rand0-T-l11", "T", "random", 60.5, 76.7, 15.4, 549), ("rand1-S-l11", "S", "random", 63.7, 80.8, 29.8, 720),
    # NAS trial (Acc/T fitness, cuts 6/9/11, placeholder time model)
    ("trial-p0", "T", "trial", 65.9, 78.1, 11.0, None), ("trial-p1", "T", "trial", 69.9, 78.4, 28.0, None),
    # official search (accuracy fitness, cuts 6-12, Pi LUT); nas-p1-l11 is the official T-l11 itself and is left out
    ("nas-p0-l11", "T", "nas", 61.9, 78.4, 11.4, 512), ("nas-p2-l11", "S", "nas", 64.1, 80.6, 22.9, 639),
    ("nas-p3-l10", "T", "nas", 64.5, 77.1, 20.3, 597), ("nas-p4-l10", "T", "nas", 65.0, 78.4, 21.3, 598),
    ("nas-p5-l11", "S", "nas", 66.6, 79.5, 24.7, 649), ("nas-p6-l11", "S", "nas", 67.0, 79.4, 26.2, 662),
    ("nas-p7-l11", "S", "nas", 67.4, 80.1, 27.2, 675), ("nas-p8-l10", "T", "nas", 67.5, 78.6, 25.9, 635),
    ("nas-p9-l10", "S", "nas", 70.8, 81.1, 39.7, 757), ("nas-p10-l10", "S", "nas", 72.7, 81.0, 41.5, 768),
    ("nas-p11-l10", "S", "nas", 73.2, 80.8, 42.9, 776), ("nas-p12-l10", "S", "nas", 73.9, 81.9, 43.0, 776),
    ("nas-p13-l10", "S", "nas", 75.1, 81.9, 44.4, 785), ("nas-t0-l10", "S", "nas", 75.0, 81.6, 44.4, 784),
    ("nas-t1-l10", "S", "nas", 75.0, 81.7, 44.5, 786), ("nas-t2-l10", "S", "nas", 74.9, 81.6, 44.4, 785),
]
TAU, RHO = 0.75, 0.90  # Kendall τ-b / Spearman ρ on the 11 validation subnets (validate_proxy.py)
T_LIMIT = 60.0

LABEL_A = {
    "T-l6": (10, 15, "start"), "T-l9": (9, 15, "start"), "T-l11": (9, -7, "start"),
    "S-l6": (0, 22, "middle"), "S-l9": (10, 15, "start"), "S-l11": (10, 16, "start"),
    "B-l6": (-10, -9, "end"), "B-l9": (0, -12, "middle"), "B-l11": (9, -8, "start"),
    "rand0-T-l11": (-11, -7, "end"), "rand1-S-l11": (-11, 4, "end"),
}
COLOR = {"T": "#257de0", "S": "#f47230", "B": "#00b894"}  # first three validated categorical slots
SUPERNET = {"T": "AutoFormer-T", "S": "AutoFormer-S", "B": "AutoFormer-B"}
INK, INK2, GRID, SURF, SHADE = "#191919", "#5c5c5c", "#e6e6e6", "#ffffff", "#f3f3f3"
FONT = "font-family=\"Helvetica, Arial, 'Liberation Sans', sans-serif\""

W = H = 560
L, R, T, B = 66, 18, 18, 58


class Frame:
    """plot area with linear or log x"""

    def __init__(self, x0, x1, y0, y1, logx=False):
        self.x0, self.x1, self.y0, self.y1, self.logx = x0, x1, y0, y1, logx

    def sx(self, v):
        f = (math.log(v / self.x0) / math.log(self.x1 / self.x0)) if self.logx else (v - self.x0) / (self.x1 - self.x0)
        return L + f * (W - L - R)

    def sy(self, v):
        return H - B - (v - self.y0) / (self.y1 - self.y0) * (H - T - B)


def fit(rows):
    xs, ys = [r[3] for r in rows], [r[4] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def marker(kind, x, y, c, opacity=1.0):
    o = f' opacity="{opacity}"' if opacity < 1 else ""
    if kind in ("nas", "trial"):
        s = 7.5
        pts = f"{x},{y - s} {x + s},{y} {x},{y + s} {x - s},{y}"
        if kind == "trial":
            return f'<polygon points="{pts}" fill="{SURF}" stroke="{c}" stroke-width="2"{o}/>'
        return f'<polygon points="{pts}" fill="{c}" stroke="{SURF}" stroke-width="1.5"{o}/>'
    if kind == "random":
        return f'<circle cx="{x}" cy="{y}" r="5" fill="{SURF}" stroke="{c}" stroke-width="2.2"{o}/>'
    return f'<circle cx="{x}" cy="{y}" r="5.5" fill="{c}" stroke="{SURF}" stroke-width="1.5"{o}/>'


def text(x, y, s, size=13, fill=INK, anchor="start", weight=None, extra=""):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}{extra}>{s}</text>'


def axes(fr, xticks, xlabel, ylabel, under=()):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
           f'<rect width="{W}" height="{H}" fill="{SURF}"/>', *under]
    for v in xticks:
        out.append(f'<line x1="{fr.sx(v)}" y1="{T}" x2="{fr.sx(v)}" y2="{H - B}" stroke="{GRID}"/>')
        out.append(text(fr.sx(v), H - B + 18, v, 12, INK2, "middle"))
    for v in range(int(fr.y0), int(fr.y1) + 1, 2):
        out.append(f'<line x1="{L}" y1="{fr.sy(v)}" x2="{W - R}" y2="{fr.sy(v)}" stroke="{GRID}"/>')
        out.append(text(L - 8, fr.sy(v) + 4, v, 12, INK2, "end"))
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="{INK2}"/>')
    out.append(text((L + W - R) / 2, H - 16, xlabel, 14, INK, "middle"))
    cy = (T + H - B) / 2
    out.append(text(20, cy, ylabel, 14, INK, "middle", extra=f' transform="rotate(-90 20 {cy})"'))
    return out


YLABEL = "Full NICv2-391 final accuracy (%)"


def fit_line(fr, a, b, xa=57, xb=75.5):
    return (f'<line x1="{fr.sx(xa)}" y1="{fr.sy(a + b * xa)}" x2="{fr.sx(xb)}" y2="{fr.sy(a + b * xb)}" '
            f'stroke="{INK2}" stroke-width="1.5" stroke-dasharray="6 4"/>')


def legend(x, y, entries, width=150):
    out = [f'<rect x="{x}" y="{y}" width="{width}" height="{20 * len(entries) + 10}" fill="{SURF}" stroke="{GRID}"/>']
    for i, (kind, c, label) in enumerate(entries):
        yy = y + 20 + 20 * i
        if kind == "fit":
            out.append(f'<line x1="{x + 6}" y1="{yy - 4}" x2="{x + 24}" y2="{yy - 4}" stroke="{INK2}" '
                       f'stroke-width="1.5" stroke-dasharray="6 4"/>')
        elif kind == "range":
            out += whisker(x + 15, yy + 3, yy - 11)
        elif kind == "front":
            out.append(f'<line x1="{x + 6}" y1="{yy - 4}" x2="{x + 24}" y2="{yy - 4}" stroke="{INK}" stroke-width="2"/>')
        else:
            out.append(marker(kind, x + 15, yy - 4, c))
        out.append(text(x + 32, yy, label, 12))
    return out


def fig_validation(val, a, b):
    fr = Frame(56, 74, 74, 88)
    out = axes(fr, range(56, 75, 2), "Proxy accuracy (%)", YLABEL)
    out.append(fit_line(fr, a, b, 57, 72.8))
    for name, sn, kind, p, f, *_ in val:
        x, y = fr.sx(p), fr.sy(f)
        out.append(marker(kind, x, y, COLOR[sn]))
        dx, dy, anc = LABEL_A[name]
        out.append(text(x + dx, y + dy, name, 11.5, INK, anc))
    out.append(text(L + 12, T + 24, f"Kendall τ = {TAU:.2f}", 13))
    out.append(text(L + 12, T + 42, f"Spearman ρ = {RHO:.2f}", 13))
    out.append(text(L + 12, T + 60, f"n = {len(val)}", 13, INK2))
    out += legend(W - R - 160, fr.sy(79.6), [
        ("official", COLOR["T"], SUPERNET["T"]), ("official", COLOR["S"], SUPERNET["S"]),
        ("official", COLOR["B"], SUPERNET["B"]), ("random", INK2, "random subnet"),
        ("fit", INK2, f"fit (n = {len(val)})")])
    return out


def fig_bias(val, picks, a, b):
    fr = Frame(56, 76, 74, 90)
    out = axes(fr, range(56, 77, 2), "Proxy accuracy (%)", YLABEL)
    out.append(fit_line(fr, a, b))
    for name, sn, kind, p, f, *_ in val:
        out.append(marker(kind, fr.sx(p), fr.sy(f), COLOR[sn], opacity=0.3))
    gaps = [f - (a + b * p) for _, _, _, p, f, *_ in picks]
    # arrow on the proxy's top pick
    top = max(picks, key=lambda r: r[3])
    x, y, ye = fr.sx(top[3]), fr.sy(top[4]), fr.sy(a + b * top[3])
    out.append(f'<circle cx="{x}" cy="{ye}" r="3" fill="{INK}"/>')
    out.append(f'<line x1="{x}" y1="{ye}" x2="{x}" y2="{y - 11}" stroke="{INK}" stroke-width="1.2"/>')
    out.append(f'<polygon points="{x - 4},{y - 17} {x + 4},{y - 17} {x},{y - 11}" fill="{INK}"/>')
    out.append(text(x - 8, (ye + y) / 2 + 4, f"{top[4] - (a + b * top[3]):+.1f} pp", 12.5, INK, "end", "600"))
    for name, sn, kind, p, f, *_ in picks:
        out.append(marker(kind, fr.sx(p), fr.sy(f), COLOR[sn]))
    out.append(text(x + 6, y + 58, "proxy's top pick", 11.5, INK, "end"))
    out.append(f'<line x1="{x}" y1="{y + 9}" x2="{x}" y2="{y + 44}" stroke="{INK2}" stroke-width="1"/>')
    out.append(text(L + 12, T + 24, f"NAS-selected subnets (n = {len(picks)}):", 13))
    out.append(text(L + 12, T + 42, f"{sum(g < 0 for g in gaps)} of {len(picks)} below the fit, "
                                    f"mean {sum(gaps) / len(gaps):+.1f} pp", 13))
    out += legend(L + 10, T + 56, [
        ("nas", COLOR["S"], "NAS search (S)"), ("nas", COLOR["T"], "NAS search (T)"),
        ("trial", COLOR["T"], "NAS trial (T)"), ("official", INK2, "validation set"),
        ("fit", INK2, f"fit (n = {len(val)})")], width=160)
    return out


def front(rows):
    """full-accuracy Pareto front over (T_learn ↓, acc ↑) among feasible rows"""
    best, pts = -1, []
    for r in sorted(rows, key=lambda r: (r[5], -r[4])):
        if r[4] > best:
            pts.append(r)
            best = r[4]
    return pts


LABEL_C = {
    "T-l6": (8, 15, "start"), "T-l9": (9, 15, "start"), "T-l11": (10, 17, "start"),
    "S-l6": (0, 20, "middle"), "S-l9": (0, 20, "middle"), "S-l11": (9, 15, "start"),
    "B-l6": (-9, -9, "end"), "B-l9": (-9, -9, "end"), "B-l11": (-9, -9, "end"),
    "rand1-S-l11": (6, 22, "start"),
}
FRONT_POS = {"nas-p0-l11": (8, 30, "start")}  # below the point, so the label stays inside the frame
FRONT_NAME = {"nas-p0-l11": "nas-p0-l11  T e192", "nas-p2-l11": "nas-p2-l11  S e320", "nas-p12-l10": "nas-p12-l10  S e320"}

# full final accuracy (%) for seeds 0 / 1 / 2 (src.seeds)
SEEDS = {
    "nas-p0-l11": (78.39, 76.92, 77.90), "nas-p2-l11": (80.57, 80.35, 80.21), "nas-p12-l10": (81.86, 81.46, 81.77),
    "T-l11": (77.10, 77.06, 76.79), "rand1-S-l11": (80.79, 81.55, 79.28),
}


def whisker(x, lo, hi, cap=4):
    st = f'stroke="{INK2}" stroke-width="1.5"'
    return [f'<line x1="{x:.1f}" y1="{lo:.1f}" x2="{x:.1f}" y2="{hi:.1f}" {st}/>',
            f'<line x1="{x - cap:.1f}" y1="{lo:.1f}" x2="{x + cap:.1f}" y2="{lo:.1f}" {st}/>',
            f'<line x1="{x - cap:.1f}" y1="{hi:.1f}" x2="{x + cap:.1f}" y2="{hi:.1f}" {st}/>']


def fig_time(rows):
    fr = Frame(8, 500, 74, 88, logx=True)
    lim = fr.sx(T_LIMIT)
    shade = [f'<rect x="{lim}" y="{T}" width="{W - R - lim}" height="{H - T - B}" fill="{SHADE}"/>']
    out = axes(fr, [10, 20, 50, 100, 200, 500], "Learn time per new object on Raspberry Pi 4, T_learn (s, log)",
               YLABEL, under=shade)
    out.append(f'<line x1="{lim}" y1="{T}" x2="{lim}" y2="{H - B}" stroke="{INK}" stroke-width="1.5"/>')
    out.append(text(lim + 6, T + 18, "60 s limit", 12, INK, weight="600"))
    out.append(text(lim + 6, T + 34, "infeasible", 12, INK2))
    feas = [r for r in rows if r[5] <= T_LIMIT and r[6] <= 1024]
    nas_front = front(feas)
    path = " ".join(f"{'M' if i == 0 else 'L'}{fr.sx(r[5]):.1f},{fr.sy(r[4]):.1f}" for i, r in enumerate(nas_front))
    out.append(f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="2"/>')
    for name, sn, kind, p, f, t, m in sorted(rows, key=lambda r: r[2] == "nas"):
        out.append(marker(kind, fr.sx(t), fr.sy(f), COLOR[sn], opacity=0.55 if kind == "nas" and r_not_front(name, nas_front) else 1.0))
    for name, sn, kind, p, f, t, m in rows:
        if name in SEEDS:
            out += whisker(fr.sx(t), fr.sy(min(SEEDS[name])), fr.sy(max(SEEDS[name])))
    for name, sn, kind, p, f, t, m in rows:
        x, y = fr.sx(t), fr.sy(f)
        if name in LABEL_C:
            dx, dy, anc = LABEL_C[name]
            out.append(text(x + dx, y + dy, name, 11.5, INK, anc))
        elif name in FRONT_NAME and not r_not_front(name, nas_front):
            dx, dy, anc = FRONT_POS.get(name, (-10, -9, "end"))
            out.append(text(x + dx, y + dy, FRONT_NAME[name], 11.5, INK, anc, "600"))
    out += legend(fr.sx(70), fr.sy(79.3), [
        ("official", COLOR["T"], SUPERNET["T"]), ("official", COLOR["S"], SUPERNET["S"]),
        ("official", COLOR["B"], SUPERNET["B"]), ("random", INK2, "random subnet"),
        ("nas", INK2, "NAS search"), ("front", INK, "front (≤ 60 s, ≤ 1 GiB)"),
        ("range", INK2, "range over 3 seeds")], width=172)
    return out


def r_not_front(name, pts):
    return name not in {r[0] for r in pts}


def main():
    val = [r for r in ROWS if r[2] in ("official", "random")]
    picks = [r for r in ROWS if r[2] in ("nas", "trial")]
    a, b = fit(val)
    rows_c = [r for r in ROWS if r[2] != "trial"]
    figs = [("proxy_validation", fig_validation(val, a, b)), ("proxy_selection_bias", fig_bias(val, picks, a, b)),
            ("nas_accuracy_vs_time", fig_time(rows_c))]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    for name, out in figs:
        path = os.path.join(root, "figures", name + ".svg")
        with open(path, "w") as fh:
            fh.write("\n".join(out + ["</svg>"]))
        print("wrote", path)
    gaps = {r[0]: round(r[4] - (a + b * r[3]), 1) for r in picks}
    print(f"fit: full = {a:.1f} + {b:.2f} × proxy; NAS gaps {gaps}")
    print("front:", [(r[0], r[5], r[4]) for r in front([r for r in rows_c if r[5] <= T_LIMIT and r[6] <= 1024])])


if __name__ == "__main__":
    main()
