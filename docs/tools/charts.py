"""Charts for the public README: total SM1 over the strict packages, and where the reduction came from.

Usage: python charts.py costs.json out_dir
"""
import json
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6", series="#257de0"),
    "dark": dict(surface="#0d1117", text="#efefef", text2="#9c9c9c", grid="#30363d", series="#338ced"),
}
ORDER = ["f56", "f57", "f58a", "f59a", "f60a", "f61a", "f67b", "f67c", "b717e25"]
NAMES = {
    "DEU_ErlangenCRC26P-23_67720_I-1": "Erlangen 67720 (left turn)",
    "DEU_ErlangenCRC26P-23_67725_I-1": "Erlangen 67725 (left turn)",
    "DEU_FlensburgCRC26E-39_11303_I-1": "Flensburg 11303 (junction)",
    "DEU_EssenCRC26P-52_69246_I-1": "Essen 69246 (junction)",
    "DEU_EssenCRC26P-52_69346_I-1": "Essen 69346 (junction)",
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


def totals_chart(d, th, out):
    totals = [sum(v["cost"] for v in d[k]["scen"].values()) for k in ORDER]
    dates = [datetime.fromisoformat(d[k]["date"]) for k in ORDER]
    xs = list(range(len(ORDER)))
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    fig.patch.set_facecolor(th["surface"])
    style(ax, th)
    ax.grid(axis="x", visible=False)
    ax.plot(xs, totals, color=th["series"], lw=2, zorder=3)
    ax.scatter(xs, totals, s=36, color=th["series"], edgecolor=th["surface"], linewidth=2, zorder=4)
    labels = {0: "7220.0  first package\nunder the December checks", 1: "6615.2", 5: "6527.0", 8: f"{totals[8]:.1f}  current"}
    for i, txt in labels.items():
        ha = "left" if i < 8 else "right"
        dy = 10 if i != 8 else 14
        ax.annotate(txt, (xs[i], totals[i]), xytext=(8 if i < 8 else 0, dy), textcoords="offset points",
                    ha=ha, va="bottom", fontsize=9.5, color=th["text"])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{dt.day} Dec\n{dt:%H:%M}" for dt in dates], fontsize=8.5, color=th["text2"])
    ax.set_ylim(6300, 7400)
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_ylabel("total SM1 (lower is better)", color=th["text2"], fontsize=9.5)
    ax.set_title("Total SM1 of the 100 submitted drives, exact-KS submissions", loc="left",
                 color=th["text"], fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)
    return totals


def reduction_chart(d, th, out):
    a, b = d["f56"]["scen"], d["b717e25"]["scen"]
    red = {k: a[k]["cost"] - b[k]["cost"] for k in a}
    top = sorted(NAMES, key=lambda k: -red[k])
    rest = sum(v for k, v in red.items() if k not in NAMES)
    rows = [(NAMES[k], red[k]) for k in top] + [(f"other {len(red) - len(top)} scenarios combined", rest)]
    total = sum(red.values())
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    fig.patch.set_facecolor(th["surface"])
    style(ax, th)
    ax.grid(axis="y", visible=False)
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, [r[1] for r in rows], height=0.62, color=th["series"], zorder=3)
    for y, (name, v) in zip(ys, rows):
        ax.text(v + 6, y, f"{v:.1f}", va="center", ha="left", fontsize=9.5, color=th["text"])
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5, color=th["text"])
    ax.set_xlim(0, max(r[1] for r in rows) * 1.12)
    ax.set_xlabel("SM1 reduction per scenario", color=th["text2"], fontsize=9.5)
    ax.set_title(f"Where the reduction of {total:.1f} (7220.0 to {7220.003131 - total:.1f}) came from",
                 loc="left", color=th["text"], fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)
    return rows, total


def main():
    d = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    for name, th in THEMES.items():
        t = totals_chart(d, th, f"{out}/sm1_by_submission_{name}.png")
        r = reduction_chart(d, th, f"{out}/reduction_by_scenario_{name}.png")
    print([round(x, 3) for x in t]); print([(n, round(v, 2)) for n, v in r[0]], round(r[1], 3))


if __name__ == "__main__":
    main()
