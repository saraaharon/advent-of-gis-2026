"""
#AdventOfGIS | Door 16: Nearest-Neighbor / Voronoi Partition
Giant's Causeway (Antrim, Northern Ireland): cooling basalt cracks into cells.

Pipeline: random nucleation seeds -> cells grow from the seeds -> Lloyd relaxation
(each seed moves to its cell centroid) -> cells settle toward hexagons, exactly
what columnar jointing does in cooling lava.

Run:   python door16_causeway_voronoi.py            (full 1080x1350 mp4, 30 fps)
       python door16_causeway_voronoi.py --test     (fast low-res preview)
Audio: put Londonderry_Air.mp3 next to this script; ffmpeg muxes it in.
Needs: numpy, scipy, matplotlib, ffmpeg on PATH.
"""
import sys, os, subprocess
import numpy as np
from scipy.spatial import Voronoi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter

TEST = "--test" in sys.argv
AUTHOR = "Sara AHARON"
AUDIO = "Londonderry_Air.mp3"
OUT_SILENT = "door16_silent.mp4"
OUT_FINAL = "door16_causeway_voronoi.mp4"

W, H = (540, 676) if TEST else (1080, 1350)   # 4:5
FPS = 30
N_CELLS = 150
N_ITERS = 16
RNG = np.random.default_rng(1700)

# map box (inside the figure), data units 0..1 in x, 0..BOXH in y
BOXW, BOXH = 1.0, 1.0
BG = "#0a0a1f"
CYAN, MAG, GRID = "#00e5ff", "#ff2bd6", "#8a93b0"
CRED = "#b4bddb"

# ---------- timeline (frames) ----------
T_GROW = 120          # cells grow from seeds
T_RELAX0, T_RELAX1 = 90, 420   # Lloyd relaxation window
T_END = 540           # hold to the end (18 s)
if TEST:
    T_GROW, T_RELAX0, T_RELAX1, T_END = 24, 18, 84, 108


def bounded_voronoi(pts):
    """Voronoi clipped to the box using the mirror trick. Returns list of polygons."""
    n = len(pts)
    m = [pts]
    m.append(np.c_[-pts[:, 0], pts[:, 1]])
    m.append(np.c_[2 * BOXW - pts[:, 0], pts[:, 1]])
    m.append(np.c_[pts[:, 0], -pts[:, 1]])
    m.append(np.c_[pts[:, 0], 2 * BOXH - pts[:, 1]])
    allp = np.vstack(m)
    vor = Voronoi(allp)
    polys = []
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        polys.append(vor.vertices[reg])
    return polys


def centroid(poly):
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    a = x * y1 - x1 * y
    A = a.sum() / 2
    if abs(A) < 1e-12:
        return poly.mean(axis=0)
    cx = ((x + x1) * a).sum() / (6 * A)
    cy = ((y + y1) * a).sum() / (6 * A)
    return np.array([cx, cy])


def poly_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ---------- precompute Lloyd trajectory ----------
seeds0 = np.c_[RNG.uniform(0.02, BOXW - 0.02, N_CELLS), RNG.uniform(0.02, BOXH - 0.02, N_CELLS)]
traj = [seeds0]
for _ in range(N_ITERS):
    polys = bounded_voronoi(traj[-1])
    traj.append(np.array([centroid(p) for p in polys]))
traj = np.array(traj)


def seeds_at(frame):
    if frame <= T_RELAX0:
        return traj[0], 0.0
    if frame >= T_RELAX1:
        return traj[-1], float(N_ITERS)
    # ease so the early iterations (big moves) play slower than the late settling
    u = (frame - T_RELAX0) / (T_RELAX1 - T_RELAX0)
    u = u ** 0.75
    k = u * N_ITERS
    i = int(np.floor(k))
    f = k - i
    f = f * f * (3 - 2 * f)
    return (1 - f) * traj[i] + f * traj[min(i + 1, N_ITERS)], k


# ---------- figure ----------
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
ax = fig.add_axes([0.06, 0.16, 0.88, 0.69])
ax.set_xlim(0, BOXW)
ax.set_ylim(0, BOXH)
ax.set_aspect("auto")
ax.axis("off")
ax.set_facecolor(BG)
k_ = W / 1080

# ---- titles ----
fig.text(0.06, 0.935, "Voronoi Partition \u00b7 Giant's Causeway", color="white", fontsize=26 * k_, fontweight="bold")
sub = fig.text(0.06, 0.903, "", color=CYAN, fontsize=15 * k_)
fig.text(0.94, 0.935, "DOOR 16 / 24", color=GRID, fontsize=13 * k_, ha="right", fontweight="bold")
fig.text(0.94, 0.903, "Antrim, Northern Ireland \u00b7 55.24\u00b0N, 6.51\u00b0W", color=GRID, fontsize=11 * k_, ha="right")

# ---- stats + legend ----
stat = fig.text(0.06, 0.125, "", color="white", fontsize=14 * k_, family="monospace")
note = fig.text(0.94, 0.125, "", color=MAG, fontsize=12 * k_, ha="right", family="monospace")
fig.text(0.06, 0.098, "\u25a0", color=CYAN, fontsize=13 * k_, va="center")
fig.text(0.085, 0.098, "6-sided (hexagonal) column", color=GRID, fontsize=11 * k_, va="center")
fig.text(0.40, 0.098, "\u25a0", color=MAG, fontsize=13 * k_, va="center")
fig.text(0.425, 0.098, "4, 5, 7+ sides", color=GRID, fontsize=11 * k_, va="center")

# ---- credits (big) ----
fig.text(0.06, 0.058, f"#AdventOfGIS | Door 16: Nearest-Neighbor / Voronoi Partition | {AUTHOR}",
         color=CRED, fontsize=13 * k_, fontweight="bold")
fig.text(0.06, 0.032, "Data: illustrative Voronoi / Lloyd relaxation (scipy)  |  Music: Traditional, Londonderry Air",
         color=CRED, fontsize=11.5 * k_)

coll_glow = PolyCollection([], facecolors="none", edgecolors=CYAN, linewidths=5 * W / 1080, alpha=0.10)
coll = PolyCollection([], linewidths=1.4 * W / 1080)
ax.add_collection(coll_glow)
ax.add_collection(coll)
dots = ax.scatter([], [], s=10 * (W / 1080) ** 2, c="white", zorder=5)


def lerp_color(c0, c1, t):
    return tuple(a + (b - a) * t for a, b in zip(c0, c1))


C_RAW = np.array(matplotlib.colors.to_rgb("#1a1633"))     # messy / non-hex basalt
C_HEX = np.array(matplotlib.colors.to_rgb("#0f6a85"))     # hexagonal column top
C_EDGE_RAW = np.array(matplotlib.colors.to_rgb("#ff2bd6"))
C_EDGE_HEX = np.array(matplotlib.colors.to_rgb("#00e5ff"))


def update(frame):
    seeds, k = seeds_at(frame)
    polys = bounded_voronoi(seeds)

    # growth factor: cells expand from seeds, leaving open cracks that close
    g = min(1.0, frame / T_GROW)
    g = 1 - (1 - g) ** 3
    shown, fcs, ecs = [], [], []
    n_hex = 0
    for p, s in zip(polys, seeds):
        sides = len(p)
        is_hex = sides == 6
        n_hex += is_hex
        q = s + (p - s) * g
        shown.append(q)
        t = 1.0 if is_hex else 0.0
        fcs.append(lerp_color(C_RAW, C_HEX, t) + (0.95,))
        ecs.append(lerp_color(C_EDGE_RAW, C_EDGE_HEX, t) + (1.0,))
    coll.set_verts(shown)
    coll.set_facecolors(fcs)
    coll.set_edgecolors(ecs)
    coll_glow.set_verts(shown)
    dots.set_offsets(seeds)

    pct = 100 * n_hex / len(polys)
    if frame < T_GROW * 0.5:
        sub.set_text("60 million years ago: cooling lava starts to crack")
    elif frame < T_RELAX1:
        sub.set_text("Each point claims its nearest territory, then relaxes")
    else:
        sub.set_text("Nature ran nearest-neighbor first")
    stat.set_text(f"Lloyd iter {int(k):02d}/{N_ITERS}  hexagonal cells {pct:3.0f}%")
    note.set_text("~40,000 real columns" if frame >= T_RELAX1 else "")
    return coll, coll_glow, dots


anim = FuncAnimation(fig, update, frames=T_END, blit=False)
writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
anim.save(OUT_SILENT, writer=writer)
print("saved", OUT_SILENT)

if os.path.exists(AUDIO):
    dur = T_END / FPS
    subprocess.run([
        "ffmpeg", "-y", "-i", OUT_SILENT, "-i", AUDIO,
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-af", f"afade=t=in:st=0:d=1,afade=t=out:st={dur - 2:.2f}:d=2",
        "-t", f"{dur:.2f}", OUT_FINAL,
    ], check=True)
    print("saved", OUT_FINAL)
else:
    print(f"{AUDIO} not found: silent video only")
