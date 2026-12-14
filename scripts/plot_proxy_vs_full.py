"""
Proxy score vs. full NICv2-391 accuracy (REPORT-nas.md §5), as two paper figures (SVG, stdlib only).

  fig a  figures/proxy_validation.svg      11 validation candidates, linear fit, Kendall τ / Spearman ρ
  fig b  figures/proxy_selection_bias.svg  the two NAS-selected subnets fall below the fit (winner's curse)

Data: Nano5 job 524916 (11 candidates) and the follow-up validation of the NAS Pareto front
(output/nas_nano5/20261212-013551.json); Learn mode, lr 0.01, 1 seed.

  python3 scripts/plot_proxy_vs_full.py
  for f in proxy_validation proxy_selection_bias; do        # macOS: PNG via QuickLook (square, 4x)
    qlmanage -t -s 2240 -o figures figures/$f.svg && mv figures/$f.svg.png figures/$f.png; done
"""

import os

# (name, supernet, kind, proxy %, full final %)
ROWS = [
    ("T-l6", "T", "official", 57.7, 75.1), ("T-l9", "T", "official", 62.3, 76.7), ("T-l11", "T", "official", 62.2, 77.1),
    ("S-l6", "S", "official", 71.3, 84.3), ("S-l9", "S", "official", 67.8, 83.1), ("S-l11", "S", "official", 64.7, 80.4),
    ("B-l6", "B", "official", 71.4, 86.0), ("B-l9", "B", "official", 65.9, 84.7), ("B-l11", "B", "official", 66.9, 84.2),
    ("rand0-T-l11", "T", "random", 60.5, 76.7), ("rand1-S-l11", "S", "random", 63.7, 80.8),
    ("NAS-p0", "T", "nas", 65.9, 78.1), ("NAS-p1", "T", "nas", 69.9, 78.4),
]
TAU, RHO = 0.75, 0.90  # Kendall τ-b / Spearman ρ on the 11 validation candidates (validate_proxy.py)

# label offsets (dx, dy, anchor) relative to the marker, placed by hand to avoid overlaps
LABEL = {
    "T-l6": (10, 15, "start"), "T-l9": (9, 15, "start"), "T-l11": (9, -7, "start"),
    "S-l6": (0, 22, "middle"), "S-l9": (10, 15, "start"), "S-l11": (10, 16, "start"),
    "B-l6": (-10, -9, "end"), "B-l9": (0, -12, "middle"), "B-l11": (9, -8, "start"),
    "rand0-T-l11": (-11, -7, "end"), "rand1-S-l11": (-11, 4, "end"),
    "NAS-p0": (-12, 4, "end"), "NAS-p1": (12, 4, "start"),
}
COLOR = {"T": "#257de0", "S": "#f47230", "B": "#00b894"}  # first three validated categorical slots
SUPERNET = {"T": "AutoFormer-T", "S": "AutoFormer-S", "B": "AutoFormer-B"}
INK, INK2, GRID, SURF = "#191919", "#5c5c5c", "#e6e6e6", "#ffffff"
FONT = "font-family=\"Helvetica, Arial, 'Liberation Sans', sans-serif\""

W = H = 560
L, R, T, B = 66, 18, 18, 58
X0, X1, Y0, Y1 = 56, 74, 74, 88


def sx(v):
    return L + (v - X0) / (X1 - X0) * (W - L - R)


def sy(v):
    return H - B - (v - Y0) / (Y1 - Y0) * (H - T - B)


def fit(rows):
    xs, ys = [r[3] for r in rows], [r[4] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def marker(kind, x, y, c, opacity=1.0):
    o = f' opacity="{opacity}"' if opacity < 1 else ""
    if kind == "nas":
        s = 8
        return (f'<polygon points="{x},{y - s} {x + s},{y} {x},{y + s} {x - s},{y}" fill="{c}" '
                f'stroke="{SURF}" stroke-width="1.5"{o}/>')
    if kind == "random":
        return f'<circle cx="{x}" cy="{y}" r="5" fill="{SURF}" stroke="{c}" stroke-width="2.2"{o}/>'
    return f'<circle cx="{x}" cy="{y}" r="5.5" fill="{c}" stroke="{SURF}" stroke-width="1.5"{o}/>'


def text(x, y, s, size=13, fill=INK, anchor="start", weight=None, extra=""):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}{extra}>{s}</text>'


def axes():
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
           f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
    for v in range(X0, X1 + 1, 2):
        out.append(f'<line x1="{sx(v)}" y1="{T}" x2="{sx(v)}" y2="{H - B}" stroke="{GRID}"/>')
        out.append(text(sx(v), H - B + 18, v, 12, INK2, "middle"))
    for v in range(Y0, Y1 + 1, 2):
        out.append(f'<line x1="{L}" y1="{sy(v)}" x2="{W - R}" y2="{sy(v)}" stroke="{GRID}"/>')
        out.append(text(L - 8, sy(v) + 4, v, 12, INK2, "end"))
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="{INK2}" stroke-width="1"/>')
    out.append(text((L + W - R) / 2, H - 16, "Proxy accuracy (%)", 14, INK, "middle"))
    cy = (T + H - B) / 2
    out.append(text(20, cy, "Full NICv2-391 final accuracy (%)", 14, INK, "middle",
                    extra=f' transform="rotate(-90 20 {cy})"'))
    return out


def fit_line(a, b):
    xa, xb = 57, 72.8
    return (f'<line x1="{sx(xa)}" y1="{sy(a + b * xa)}" x2="{sx(xb)}" y2="{sy(a + b * xb)}" '
            f'stroke="{INK2}" stroke-width="1.5" stroke-dasharray="6 4"/>')


def legend(x, y, entries):
    """entries: (kind, color, label); a white box so the grid does not run through it."""
    h = 20 * len(entries) + 10
    out = [f'<rect x="{x}" y="{y}" width="150" height="{h}" fill="{SURF}" stroke="{GRID}"/>']
    for i, (kind, c, label) in enumerate(entries):
        yy = y + 20 + 20 * i
        if kind == "fit":
            out.append(f'<line x1="{x + 6}" y1="{yy - 4}" x2="{x + 24}" y2="{yy - 4}" stroke="{INK2}" '
                       f'stroke-width="1.5" stroke-dasharray="6 4"/>')
        else:
            out.append(marker(kind, x + 15, yy - 4, c))
        out.append(text(x + 32, yy, label, 12))
    return out


def fig_validation(val, a, b):
    out = axes()
    out.append(fit_line(a, b))
    for name, sn, kind, p, f in val:
        x, y = sx(p), sy(f)
        out.append(marker(kind, x, y, COLOR[sn]))
        dx, dy, anc = LABEL[name]
        out.append(text(x + dx, y + dy, name, 11.5, INK, anc))
    out.append(text(L + 12, T + 24, f"Kendall τ = {TAU:.2f}", 13))
    out.append(text(L + 12, T + 42, f"Spearman ρ = {RHO:.2f}", 13))
    out.append(text(L + 12, T + 60, f"n = {len(val)}", 13, INK2))
    out += legend(W - R - 160, sy(79.6), [
        ("official", COLOR["T"], SUPERNET["T"]), ("official", COLOR["S"], SUPERNET["S"]),
        ("official", COLOR["B"], SUPERNET["B"]), ("random", INK2, "random subnet"),
        ("fit", INK2, f"fit (n = {len(val)})")])
    return out


def fig_bias(val, nas, a, b):
    out = axes()
    out.append(fit_line(a, b))
    for name, sn, kind, p, f in val:
        out.append(marker(kind, sx(p), sy(f), COLOR[sn], opacity=0.35))
    for name, sn, kind, p, f in nas:
        x, y, ye = sx(p), sy(f), sy(a + b * p)
        gap = f - (a + b * p)
        out.append(f'<line x1="{x}" y1="{ye}" x2="{x}" y2="{y - 10}" stroke="{INK}" stroke-width="1.2"/>')
        out.append(f'<polygon points="{x - 4},{y - 16} {x + 4},{y - 16} {x},{y - 10}" fill="{INK}"/>')
        out.append(f'<circle cx="{x}" cy="{ye}" r="3" fill="{INK}"/>')
        mid = (ye + y) / 2
        side, anc = (8, "start") if name == "NAS-p1" else (-8, "end")
        out.append(text(x + side, mid + 4, f"{gap:+.1f} pp", 12.5, INK, anc, "600"))
        out.append(marker(kind, x, y, COLOR[sn]))
        dx, dy, anc = LABEL[name]
        out.append(text(x + dx, y + dy, name, 12, INK, anc, "600"))
    out.append(text(L + 12, T + 24, "Proxy-selected subnets fall", 13))
    out.append(text(L + 12, T + 42, "below the validation fit", 13))
    out += legend(L + 10, T + 58, [
        ("nas", COLOR["T"], "NAS-selected (T)"), ("official", INK2, "validation set"),
        ("fit", INK2, f"fit (n = {len(val)})")])
    return out


def main():
    val = [r for r in ROWS if r[2] != "nas"]
    nas = [r for r in ROWS if r[2] == "nas"]
    a, b = fit(val)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    for name, out in [("proxy_validation", fig_validation(val, a, b)), ("proxy_selection_bias", fig_bias(val, nas, a, b))]:
        path = os.path.join(root, "figures", name + ".svg")
        with open(path, "w") as fh:
            fh.write("\n".join(out + ["</svg>"]))
        print("wrote", path)
    print(f"fit: full = {a:.1f} + {b:.2f} × proxy; residuals " +
          ", ".join(f"{r[0]} {r[4] - (a + b * r[3]):+.1f}" for r in nas))


if __name__ == "__main__":
    main()
