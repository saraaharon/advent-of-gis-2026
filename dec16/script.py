"""
#AdventOfGIS | Door 16: Nearest-Neighbor / Voronoi Partition | Giant's Causeway
Same layout as doors 4-15 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models cooling basalt column formation at Giant's Causeway (55.2408° N, 6.5116° W):
seed centers nucleate on the headland, expand via nearest-neighbor Voronoi tessellation,
and lock into polygonal basalt columns colored by vertex count (5, 6, 7, 8 sides).

Usage:
  python 16.py --still        # preview PNG
  python 16.py --still=10.0   # preview at t = 10.0 s
  python 16.py                # full video (+ audio if found beside the script)

Needs: numpy, scipy, matplotlib, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.path import Path
from matplotlib.collections import PolyCollection
from scipy.spatial import Voronoi

# ---------------------------------------------------------------- config
DOOR_NUM = 16
PLACE = "Giant's Causeway"
WHAT = "Voronoi basalt column tessellation"
AUDIO = "Londonderry_Air.mp3"
AUDIO_START = 0.0
OUT = f"door{DOOR_NUM:02d}_giants_causeway.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "basalt_sides", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- geometry
def make_causeway_headland():
    """
    Stylized coastal promontory geometry inspired by Giant's Causeway (Grand, Middle & Little Causeways
    jutting north into the Atlantic between Port Ganny and Port Noffer), in local metres.
    """
    coast = np.array([
        [0.0, 22.0],
        [18.0, 26.0],
        [34.0, 33.0],
        [46.0, 48.0],   # Little Causeway lobe
        [52.0, 62.0],
        [60.0, 56.0],
        [66.0, 44.0],
        [75.0, 58.0],   # Middle Causeway (Honeycomb)
        [84.0, 82.0],
        [93.0, 78.0],
        [98.0, 58.0],
        [106.0, 74.0],  # Grand Causeway jutting north into the sea
        [114.0, 104.0],
        [123.0, 118.0],
        [132.0, 112.0],
        [137.0, 88.0],
        [142.0, 62.0],
        [152.0, 46.0],  # Port Noffer cove
        [168.0, 38.0],
        [186.0, 34.0],
        [200.0, 30.0],
        [200.0, 0.0],
        [0.0, 0.0],
        [0.0, 22.0],
    ], dtype=float)
    return coast


def clip_polygon_to_box(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman clipping against axis-aligned bounding box."""
    def clip_edge(pts, inside_fn, intersect_fn):
        if len(pts) == 0:
            return pts
        out = []
        s = pts[-1]
        for e in pts:
            if inside_fn(e):
                if not inside_fn(s):
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif inside_fn(s):
                out.append(intersect_fn(s, e))
            s = e
        return np.array(out, dtype=float) if out else np.empty((0, 2), dtype=float)

    p = poly
    p = clip_edge(p, lambda v: v[0] >= x0, lambda a, b: [x0, a[1] + (b[1] - a[1]) * (x0 - a[0]) / (b[0] - a[0] + 1e-12)])
    p = clip_edge(p, lambda v: v[0] <= x1, lambda a, b: [x1, a[1] + (b[1] - a[1]) * (x1 - a[0]) / (b[0] - a[0] + 1e-12)])
    p = clip_edge(p, lambda v: v[1] >= y0, lambda a, b: [a[0] + (b[0] - a[0]) * (y0 - a[1]) / (b[1] - a[1] + 1e-12), y0])
    p = clip_edge(p, lambda v: v[1] <= y1, lambda a, b: [a[0] + (b[0] - a[0]) * (y1 - a[1]) / (b[1] - a[1] + 1e-12), y1])
    return p


def build_voronoi_columns(coast, spacing=4.6, jitter=1.15, seed=16):
    """
    Generates perturbed hexagonal basalt cooling centers clipped to the Causeway promontory,
    computes finite Voronoi polygons, and counts polygon sides (5, 6, 7, 8).
    """
    rng = np.random.default_rng(seed)
    poly_path = Path(coast)

    dy = spacing * np.sqrt(3) / 2.0
    xs_grid = np.arange(-10.0, 210.0, spacing)
    ys_grid = np.arange(-10.0, 130.0, dy)
    raw_seeds = []
    for row_i, yv in enumerate(ys_grid):
        offset = 0.5 * spacing if (row_i % 2 == 1) else 0.0
        for xv in xs_grid:
            px = xv + offset + rng.normal(0.0, jitter)
            py = yv + rng.normal(0.0, jitter)
            raw_seeds.append([px, py])
    raw_seeds = np.array(raw_seeds, dtype=float)

    inside_mask = poly_path.contains_points(raw_seeds)
    seeds = raw_seeds[inside_mask]

    pad_pts = np.array([
        [-120, -120], [100, -120], [320, -120],
        [-120, 60],                [320, 60],
        [-120, 240],  [100, 240],  [320, 240],
    ], dtype=float)
    all_pts = np.vstack([seeds, pad_pts])
    vor = Voronoi(all_pts)

    cells = []
    valid_seeds = []
    side_counts = []

    for idx in range(len(seeds)):
        reg_idx = vor.point_region[idx]
        verts_idx = vor.regions[reg_idx]
        if -1 in verts_idx or len(verts_idx) < 3:
            continue
        poly = vor.vertices[verts_idx]
        c = poly.mean(axis=0)
        ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
        poly = poly[np.argsort(ang)]
        poly = clip_polygon_to_box(poly, 1.0, 1.0, 199.0, 122.0)
        if len(poly) < 3:
            continue

        diffs = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
        poly_clean = poly[diffs > 0.35]
        if len(poly_clean) < 3:
            poly_clean = poly

        n_sides = int(np.clip(len(poly_clean), 5, 8))
        cells.append(poly_clean)
        valid_seeds.append(seeds[idx])
        side_counts.append(n_sides)

    return np.array(valid_seeds), cells, np.array(side_counts, dtype=int)


def resolve_audio_path(default_path):
    """Finds audio next to the script if default_path is not already present."""
    if os.path.exists(default_path):
        return default_path
    here = os.path.dirname(os.path.abspath(__file__))
    candidate_same_name = os.path.join(here, os.path.basename(default_path))
    if os.path.exists(candidate_same_name):
        return candidate_same_name
    script_name = os.path.basename(__file__)
    for fname in sorted(os.listdir(here)):
        if fname == script_name:
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext in (".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac"):
            return os.path.join(here, fname)
    return default_path


# ---------------------------------------------------------------- render
def main():
    audio_file = resolve_audio_path(AUDIO)
    coast = make_causeway_headland()
    seeds, cells, side_counts = build_voronoi_columns(coast)

    n_all = len(seeds)
    hex_pct = 100.0 * np.mean(side_counts == 6) if n_all > 0 else 0.0

    x0, y0, x1, y1 = -6.0, -4.0, 206.0, 128.0
    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2.0
        x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2.0
        y0 -= d; y1 += d

    anchor = np.array([121.0, 92.0])
    ping_dist = np.hypot(seeds[:, 0] - anchor[0], seeds[:, 1] - anchor[1]) if n_all > 0 else np.zeros(0)
    rmax = max(np.hypot(cx - anchor[0], cy - anchor[1]) for cx in (x0, x1) for cy in (y0, y1))

    norm_sides = np.clip((side_counts - 5.0) / 3.0, 0.0, 1.0) if n_all > 0 else np.zeros(0)
    cell_rgb = CMAP(norm_sides)[:, :3] if n_all > 0 else np.zeros((0, 3))
    base_rgb = np.array(to_rgb("#9aa5d6"))

    centroids = np.array([c.mean(axis=0) for c in cells]) if n_all > 0 else np.zeros((0, 2))
    rel_polys = [c - centroids[i] for i, c in enumerate(cells)]

    hex_indices = np.where(side_counts == 6)[0] if n_all > 0 else np.array([], dtype=int)
    if len(hex_indices) > 0:
        best_hex = hex_indices[np.argmin(np.hypot(seeds[hex_indices, 0] - 118.0, seeds[hex_indices, 1] - 84.0))]
        ex_seed = seeds[best_hex]
    else:
        ex_seed = anchor

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_GROW0, T_GROW1 = R + 0.3, R + 5.5
    T_COL0, T_COL1 = R + 4.5, R + 9.5
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    sea_patch = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#0d112b", alpha=0.35, zorder=0)
    ax.add_patch(sea_patch)
    (coast_glow,) = ax.plot(coast[:, 0], coast[:, 1], color=TEAL, lw=6.0, alpha=0.0, zorder=1)
    (coast_line,) = ax.plot(coast[:, 0], coast[:, 1], color=TEAL, lw=1.4, alpha=0.0, zorder=2)

    poly_coll = PolyCollection(
        cells,
        facecolors=np.zeros((n_all, 4)),
        edgecolors=np.zeros((n_all, 4)),
        linewidths=1.05,
        zorder=3,
    )
    ax.add_collection(poly_coll)

    sc = ax.scatter(
        seeds[:, 0] if n_all > 0 else [],
        seeds[:, 1] if n_all > 0 else [],
        s=np.full(n_all, 12.0, dtype=float),
        c=np.zeros((n_all, 4)),
        linewidths=0,
        zorder=5,
    )

    ax.set_aspect("equal")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    th = np.linspace(0, 2 * np.pi, 240)
    rings = []
    for delay, col in ((0.0, PINK), (0.5, TEAL)):
        (g,) = ax.plot([], [], color=col, lw=9, alpha=0, zorder=6)
        (l,) = ax.plot([], [], color=col, lw=2.2, alpha=0, zorder=6)
        rings.append((g, l, delay))

    rad0 = (x1 - x0) * 0.014
    (pk_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    pk_dot = ax.scatter([ex_seed[0]], [ex_seed[1]], s=28, c="#ffffff", alpha=0, zorder=9)
    pk_txt = ax.annotate(
        f"6-sided column  ({hex_pct:.0f}% hex)",
        tuple(ex_seed),
        xytext=(14, 12),
        textcoords="offset points",
        ha="left",
        color="#ffffff",
        size=9.5,
        weight="bold",
        alpha=0,
        zorder=9,
    )

    title = fig.text(
        0.06, 0.93, f"Voronoi Partition · {PLACE}",
        color="white", size=21, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Nearest-neighbor growth forming polygonal basalt columns",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, f"Ping  →  {PLACE} (55.24°N, 6.51°W)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Nearest-Neighbor / Voronoi Partition | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Traditional, Londonderry Air",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Polygon sides", color=TXT, size=11, va="center")
    fig.text(0.228, ly, "5", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.236, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.395, ly, "8", color=TXT, size=11, va="center")
    fig.text(0.435, ly, f"·  {hex_pct:.0f}% hexagonal", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        ca = ss(0.1, 1.3, t)
        coast_glow.set_alpha(0.15 * ca * (0.8 + 0.2 * beat))
        coast_line.set_alpha(0.55 * ca)

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax)) if n_all > 0 else np.zeros(0)
        grow_global = ss(T_GROW0, T_GROW1, t)
        cell_scale = np.clip(0.18 + 0.82 * reveal * grow_global, 0.0, 1.0) if n_all > 0 else np.zeros(0)

        scaled_verts = [
            centroids[i] + rel_polys[i] * cell_scale[i]
            for i in range(n_all)
        ]
        poly_coll.set_verts(scaled_verts)

        w_col = ss(T_COL0, T_COL1, t)
        face_rgb = base_rgb[None, :] * (1.0 - w_col) + cell_rgb * w_col
        face_a = reveal * (0.14 + 0.34 * w_col * (0.88 + 0.12 * beat))
        edge_a = reveal * (0.28 + 0.62 * grow_global)

        poly_coll.set_facecolors(np.c_[face_rgb, face_a])
        poly_coll.set_edgecolors(np.c_[face_rgb, edge_a])

        seed_a = reveal * (0.85 - 0.50 * w_col)
        sz_val = 11.0 - 4.5 * w_col + 2.0 * beat
        sc.set_sizes(np.full(n_all, sz_val, dtype=float))
        sc.set_facecolors(np.c_[face_rgb, np.clip(seed_a, 0, 1)])

        n_rev = int(reveal.sum()) if (R and t < R + 1.5 and n_all > 0) else n_all
        counter.set_text(f"{n_rev:,} columns")

        if t >= T_GROW0:
            pct_lock = 100.0 * ss(T_GROW0, T_GROW1, t)
            bw_txt.set_text(f"Voronoi tessellation · {pct_lock:3.0f}% packed")
            bw_txt.set_alpha(ss(T_GROW0, T_GROW0 + 0.8, t))

        pa_ = ss(T_COL0 + 0.8, T_COL0 + 2.4, t)
        rp = rad0 * (1 + 0.55 * beat)
        pk_ring.set_data(ex_seed[0] + rp * np.cos(th), ex_seed[1] + rp * np.sin(th))
        pk_ring.set_alpha(pa_ * (0.5 + 0.5 * beat))
        pk_dot.set_alpha(pa_)
        pk_txt.set_alpha(pa_)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_COL1 + 1.0
        frame(t)
        fig.savefig("door16_causeway_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door16_causeway_still.png (t={t}s, {n_all:,} columns, {hex_pct:.1f}% hex)")
        return

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
    ]
    if os.path.exists(audio_file):
        cmd += [
            "-ss", str(AUDIO_START), "-i", audio_file,
            "-af", f"afade=t=in:d=1.0,afade=t=out:st={DUR - 2.5}:d=2.5",
            "-c:a", "aac", "-b:a", "192k",
        ]
    else:
        print(f"[!] no audio at {audio_file} - video will be silent")
    cmd += ["-t", str(DUR), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", OUT]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(DUR * FPS)
    for i in range(total):
        proc.stdin.write(frame(i / FPS).tobytes())
        if i % 30 == 0:
            print(f"{i}/{total}", end="\r")
    proc.stdin.close()
    proc.wait()
    print(f"\nsaved {OUT}  ({DUR:.1f}s)")


if __name__ == "__main__":
    main()
