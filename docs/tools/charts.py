"""Charts for the public README: total SM1 of every counted submission, and the change per scenario.

Usage: python charts.py package_costs.json early_totals.json out_dir
"""
import json
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6", series="#257de0",
                  early="#8c8c8c", up="#ec4647", down="#257de0"),
    "dark": dict(surface="#0d1117", text="#efefef", text2="#9c9c9c", grid="#30363d", series="#338ced",
                 early="#8c8c8c", up="#eb6263", down="#338ced"),
}
ORDER = ["f56", "f57", "f58a", "f59a", "f60a", "f61a", "f67b", "f67c", "b717e25", "f68a", "f68b"]
FIRST, FINAL = "f56", "f68b"
NAMES = {
    "DEU_ErlangenCRC26P-23_67720_I-1": "Erlangen 67720 (left turn)",
    "DEU_ErlangenCRC26P-23_67725_I-1": "Erlangen 67725 (left turn)",
    "DEU_EssenCRC26P-52_69246_I-1": "Essen 69246 (junction)",
    "DEU_EssenCRC26P-52_69346_I-1": "Essen 69346 (junction)",
    "DEU_FlensburgCRC26E-39_11303_I-1": "Flensburg 11303 (junction)",
}


def style(ax, th):
    ax.set_facecolor(th["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["grid"])
    ax.tick_params(colors=th["text2"], labelsize=9.5, length=0)
    ax.grid(color=th["grid"], lw=0.8)
    ax.set_axisbelow(True)


def total(d, k):
    return sum(v["cost"] for v in d[k]["scen"].values())


def totals_chart(d, early, th, out):
    ex = [datetime.fromisoformat(p["date"]) for p in early]
    ey = [p["total"] for p in early]
    sx = [datetime.fromisoformat(d[k]["date"]) for k in ORDER]
    sy = [total(d, k) for k in ORDER]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(th["surface"])
    style(ax, th)
    ax.grid(axis="x", visible=False)
    ax.plot(ex, ey, color=th["early"], lw=2, zorder=3)
    ax.scatter(ex, ey, s=30, color=th["early"], edgecolor=th["surface"], linewidth=1.5, zorder=4)
    ax.plot(sx, sy, color=th["series"], lw=2, zorder=3)
    ax.scatter(sx, sy, s=36, color=th["series"], edgecolor=th["surface"], linewidth=2, zorder=4)

    def note(x, y, txt, dx, dy, ha="left"):
        ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="bottom",
                    fontsize=9.5, color=th["text"])
    note(ex[0], ey[0], f"{ey[0]:.1f}  first complete submission", 8, 2)
    note(ex[-1], ey[-1], f"{ey[-1]:.1f}", 0, -20, "center")
    note(sx[0], sy[0], f"{sy[0]:.1f}  first package under\nthe 2 December checks", 6, 30, "left")
    note(sx[-3], sy[-3], f"{sy[-3]:.1f}", -28, -20, "center")
    note(sx[-2], sy[-2], f"{sy[-2]:.1f}  every drive planned from\nrun-time information only", 10, 12, "right")
    note(sx[-1], sy[-1], f"{sy[-1]:.1f}  final", 16, -20, "right")
    ax.text(ex[4], 8900, "rules before 2 December", color=th["text2"], fontsize=9.5, ha="left")
    ax.text(sx[1], 5850, "exact KS, BMW 320i", color=th["text2"], fontsize=9.5, ha="left")
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[22, 25, 28, 1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_ylim(5500, 15800)
    ax.set_ylabel("total SM1 (lower is better)", color=th["text2"], fontsize=9.5)
    ax.set_title("Total SM1 of the 100 submitted drives, by submission", loc="left",
                 color=th["text"], fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)
    return ey, sy


def change_chart(d, th, out):
    a, b = d[FIRST]["scen"], d[FINAL]["scen"]
    ch = {k: b[k]["cost"] - a[k]["cost"] for k in a}
    keys = sorted(NAMES, key=lambda k: ch[k])
    rest = sum(v for k, v in ch.items() if k not in NAMES)
    rows = [(NAMES[k], ch[k]) for k in keys] + [(f"other {len(ch) - len(keys)} scenarios combined", rest)]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    fig.patch.set_facecolor(th["surface"])
    style(ax, th)
    ax.grid(axis="y", visible=False)
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, [r[1] for r in rows], height=0.62, color=[th["up"] if r[1] > 0 else th["down"] for r in rows], zorder=3)
    ax.axvline(0, color=th["text2"], lw=0.8, zorder=2)
    lo, hi = min(r[1] for r in rows), max(r[1] for r in rows)
    span = hi - lo
    for y, (name, v) in zip(ys, rows):
        ax.text(v + (0.015 * span if v >= 0 else -0.015 * span), y, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9.5, color=th["text"])
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5, color=th["text"])
    ax.set_xlim(lo - 0.14 * span, hi + 0.14 * span)
    ax.set_xlabel("change in SM1 per scenario (negative = cheaper)", color=th["text2"], fontsize=9.5)
    ta, tb = total(d, FIRST), total(d, FINAL)
    ax.set_title(f"Change per scenario, first package under the 2 December checks ({ta:.1f})\nto the final package ({tb:.1f})",
                 loc="left", color=th["text"], fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)
    return rows


def main():
    d = json.load(open(sys.argv[1]))
    early = json.load(open(sys.argv[2]))["pushes"]
    out = sys.argv[3]
    for name, th in THEMES.items():
        ey, sy = totals_chart(d, early, th, f"{out}/sm1_by_submission_{name}.png")
        rows = change_chart(d, th, f"{out}/change_by_scenario_{name}.png")
    print([round(x, 2) for x in ey]); print([round(x, 3) for x in sy]); print([(n, round(v, 2)) for n, v in rows])


if __name__ == "__main__":
    main()
