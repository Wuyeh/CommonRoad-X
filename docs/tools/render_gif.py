"""Render a submitted drive (ego + recorded traffic) as an animated GIF.

Usage: python render_gif.py <solutions_dir>/<scenario_id> <out.gif> "<title>" [pad_m]
"""
import sys
import xml.etree.ElementTree as ET
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib import animation
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.geometry.shape import Rectangle, Polygon, Circle, ShapeGroup

warnings.filterwarnings("ignore")

EGO_L, EGO_W = 4.508, 1.610          # BMW 320i
SURFACE = "#ffffff"
ROAD = "#e4e4e4"
LANE_LINE = "#ffffff"
EGO = "#f47230"                      # categorical slot 2 (orange)
TRAFFIC = "#257de0"                  # categorical slot 1 (blue)
GOAL = "#00b894"                     # categorical slot 3 (aqua)
TEXT = "#191919"
TEXT2 = "#666666"


def read_ks_trajectory(path):
    root = ET.parse(path).getroot()
    states = []
    for st in root.iter("ksState"):
        g = lambda k: float(st.find(k).text)
        states.append((int(st.find("time").text), g("x"), g("y"), g("orientation"), g("velocity")))
    states.sort()
    return np.array(states)


def rect_corners(x, y, th, length, width):
    c, s = np.cos(th), np.sin(th)
    hl, hw = length / 2, width / 2
    pts = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    return pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def shape_polys(shape):
    if isinstance(shape, ShapeGroup):
        out = []
        for sh in shape.shapes:
            out += shape_polys(sh)
        return out
    if isinstance(shape, (Rectangle, Polygon)):
        return [np.asarray(shape.vertices)]
    if isinstance(shape, Circle):
        a = np.linspace(0, 2 * np.pi, 24)
        return [shape.center + shape.radius * np.c_[np.cos(a), np.sin(a)]]
    return []


def main():
    scen_dir, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
    pad = float(sys.argv[4]) if len(sys.argv) > 4 else 18.0
    scenario, pps = CommonRoadFileReader(f"{scen_dir}/scenario.xml").open()
    pp = list(pps.planning_problem_dict.values())[0]
    ego = read_ks_trajectory(f"{scen_dir}/solution.xml")
    T = int(ego[-1, 0])

    goal_polys = []
    for gs in pp.goal.state_list:
        if getattr(gs, "position", None) is not None:
            goal_polys += shape_polys(gs.position)

    xs = np.r_[ego[:, 1]]
    ys = np.r_[ego[:, 2]]
    x0, x1 = xs.min() - pad, xs.max() + pad
    y0, y1 = ys.min() - pad, ys.max() + pad
    y1 += float(sys.argv[5]) if len(sys.argv) > 5 else 0.0   # extra room above the drive for the title
    # 16:9 frame around the drive
    w, h = x1 - x0, y1 - y0
    target = 16 / 9
    if w / h < target:
        cx = (x0 + x1) / 2; w = h * target; x0, x1 = cx - w / 2, cx + w / 2
    else:
        cy = (y0 + y1) / 2; h = w / target; y0, y1 = cy - h / 2, cy + h / 2

    fig = plt.figure(figsize=(7.2, 4.05), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_facecolor(SURFACE)

    for ll in scenario.lanelet_network.lanelets:
        poly = np.vstack([ll.left_vertices, ll.right_vertices[::-1]])
        ax.add_patch(MplPolygon(poly, closed=True, fc=ROAD, ec=ROAD, lw=0.6, zorder=1))
    for ll in scenario.lanelet_network.lanelets:
        for v in (ll.left_vertices, ll.right_vertices):
            ax.plot(v[:, 0], v[:, 1], color=LANE_LINE, lw=0.7, zorder=2, solid_capstyle="round")
    for gp in goal_polys:
        ax.add_patch(MplPolygon(gp, closed=True, fc=GOAL, ec=GOAL, alpha=0.22, lw=1.0, zorder=3))

    ax.plot(ego[:, 1], ego[:, 2], color=EGO, lw=1.0, ls=(0, (3, 3)), alpha=0.55, zorder=4)
    trail, = ax.plot([], [], color=EGO, lw=2.0, zorder=5, solid_capstyle="round")
    ego_patch = MplPolygon(rect_corners(*ego[0, 1:4], EGO_L, EGO_W), closed=True, fc=EGO, ec="white", lw=1.0, zorder=7)
    ax.add_patch(ego_patch)
    traffic_patches = []

    ax.text(0.015, 0.965, title, transform=ax.transAxes, ha="left", va="top", fontsize=10.5, color=TEXT,
            weight="bold", zorder=10, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2.5))
    info = ax.text(0.015, 0.035, "", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=TEXT,
                   zorder=10, family="DejaVu Sans Mono", bbox=dict(fc="white", ec="none", alpha=0.85, pad=2.5))
    # legend (identity is never colour alone: labels next to swatches)
    for i, (lab, col, a) in enumerate([("goal", GOAL, 0.35), ("traffic", TRAFFIC, 1.0), ("ego", EGO, 1.0)]):
        yy = 0.035 + i * 0.06
        ax.add_patch(plt.Rectangle((0.885, yy + 0.006), 0.03, 0.032, transform=ax.transAxes,
                                   fc=col, alpha=a, ec="none", zorder=10))
        ax.text(0.925, yy, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=TEXT2, zorder=10)
    # 10 m scale bar
    sx = x1 - (x1 - x0) * 0.03 - 10; sy = y1 - (y1 - y0) * 0.06
    ax.plot([sx, sx + 10], [sy, sy], color=TEXT2, lw=2, zorder=10)
    ax.text(sx + 5, sy + (y1 - y0) * 0.015, "10 m", ha="center", va="bottom", fontsize=8.5, color=TEXT2, zorder=10)

    def frame(k):
        nonlocal traffic_patches
        t, x, y, th, v = ego[k]
        ego_patch.set_xy(rect_corners(x, y, th, EGO_L, EGO_W))
        trail.set_data(ego[: k + 1, 1], ego[: k + 1, 2])
        for p in traffic_patches:
            p.remove()
        traffic_patches = []
        for o in scenario.dynamic_obstacles:
            occ = o.occupancy_at_time(int(t))
            if occ is None:
                continue
            for poly in shape_polys(occ.shape):
                p = MplPolygon(poly, closed=True, fc=TRAFFIC, ec="white", lw=0.8, zorder=6)
                ax.add_patch(p); traffic_patches.append(p)
        info.set_text(f"t = {t / 10:4.1f} s   v = {v:4.1f} m/s")
        return [ego_patch, trail, info] + traffic_patches

    frames = list(range(len(ego))) + [len(ego) - 1] * 12   # hold the last frame ~1.2 s
    anim = animation.FuncAnimation(fig, frame, frames=frames, blit=False)
    anim.save(out, writer=animation.PillowWriter(fps=10))
    print(out, len(ego), "steps")


if __name__ == "__main__":
    main()
