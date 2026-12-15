"""
#AdventOfGIS | Door 18: Satellite Ground-Track Swath | Baikonur steppe
Same layout as doors 4-17 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models a satellite ground-track and observation swath sweeping across the Baikonur steppe
(~45.96° N, 63.30° E), over a layered steppe backdrop (optional background JSON/GeoJSON
plus terrain contours, Syr Darya meanders, and steppe basins), coloring observation
samples by proximity to the active swath / ground-track.

Usage:
  python 18.py --still        # preview PNG
  python 18.py --still=11.0   # preview at t = 11.0 s
  python 18.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import json, os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.path import Path

# ---------------------------------------------------------------- config
DOOR_NUM = 18
PLACE = "Baikonur steppe"
WHAT = "Orbital ground-track, swath & steppe terrain backdrop"
BG_JSON = "baikonur.json"
AUDIO = "In_the_Steppes_of_Central_Asia.mp3"
AUDIO_START = "00:01:38"
OUT = f"door{DOOR_NUM:02d}_baikonur_steppe.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
MAX_DRAW = 2600
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "swath_prox", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)
TERRAIN_CMAP = LinearSegmentedColormap.from_list(
    "steppe_terrain", ["#0a071c", "#141033", "#1d1747", "#271e59"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- optional json backdrop
def _extract_rings_from_geom(geom):
    rings = []
    if not geom:
        return rings
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Polygon" and coords:
        for ring in coords:
            arr = np.asarray(ring, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                rings.append(arr[:, :2])
    elif gtype == "MultiPolygon" and coords:
        for poly in coords:
            for ring in poly:
                arr = np.asarray(ring, dtype=float)
                if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                    rings.append(arr[:, :2])
    elif gtype in ("LineString", "MultiLineString") and coords:
        lines = coords if gtype == "MultiLineString" else [coords]
        for line in lines:
            arr = np.asarray(line, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                rings.append(arr[:, :2])
    return rings


def load_optional_bg_json(path, sx_max, sy_max):
    """Loads optional JSON/GeoJSON background geometries normalized to [0..sx_max] x [0..sy_max]."""
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []

    raw_rings = []
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            for feat in data.get("features", []):
                raw_rings.extend(_extract_rings_from_geom(feat.get("geometry")))
        elif data.get("type") == "Feature":
            raw_rings.extend(_extract_rings_from_geom(data.get("geometry")))
        elif "type" in data and "coordinates" in data:
            raw_rings.extend(_extract_rings_from_geom(data))
        else:
            for key in ("coordinates", "coords", "polygon", "outline", "rings", "features"):
                if key in data and isinstance(data[key], list):
                    for item in data[key]:
                        arr = np.asarray(item, dtype=float)
                        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                            raw_rings.append(arr[:, :2])
                    break
    elif isinstance(data, list):
        for item in data:
            arr = np.asarray(item, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
                raw_rings.append(arr[:, :2])

    if not raw_rings:
        return []

    all_xy = np.vstack(raw_rings)
    x_min, y_min = all_xy.min(axis=0)
    x_max, y_max = all_xy.max(axis=0)
    span_x = max(float(x_max - x_min), 1e-6)
    span_y = max(float(y_max - y_min), 1e-6)
    scale = min(sx_max * 0.92 / span_x, sy_max * 0.90 / span_y)
    ox = 0.04 * sx_max + 0.5 * (sx_max * 0.92 - span_x * scale)
    oy = 0.05 * sy_max + 0.5 * (sy_max * 0.90 - span_y * scale)

    norm_rings = []
    for r in raw_rings:
        nr = np.column_stack([ox + (r[:, 0] - x_min) * scale, oy + (r[:, 1] - y_min) * scale])
        norm_rings.append(nr)
    return norm_rings


# ---------------------------------------------------------------- data
def build_steppe_and_swath(seed=18):
    """
    Generates a Baikonur steppe domain (in km), terrain relief grid, Syr Darya river corridor,
    steppe basins/lakes, an inclined satellite ground-track, swath ribbon, and sample points.
    """
    rng = np.random.default_rng(seed)

    sx_max, sy_max = 240.0, 160.0

    # Gentle steppe relief field for subtle contour lines & shading
    gx = np.linspace(0.0, sx_max, 140)
    gy = np.linspace(0.0, sy_max, 100)
    GX, GY = np.meshgrid(gx, gy)
    relief = (
        0.55 * np.sin(GX * 0.028 + 0.4) * np.cos(GY * 0.035 - 0.2)
        + 0.30 * np.cos((GX - GY) * 0.045)
        + 0.15 * np.sin(GX * 0.085) * np.sin(GY * 0.075)
    )

    # Syr Darya river corridor + minor steppe tributaries
    t_riv = np.linspace(0.0, 1.0, 160)
    riv_x = 6.0 + 228.0 * t_riv
    riv_y = 36.0 + 15.0 * np.sin(2.4 * np.pi * t_riv - 0.5) + 5.0 * np.cos(5.5 * np.pi * t_riv)
    river = np.column_stack([riv_x, riv_y])

    trib1 = np.column_stack([
        np.linspace(28.0, 68.0, 35),
        78.0 - 38.0 * np.linspace(0.0, 1.0, 35) ** 1.15 + 3.5 * np.sin(np.linspace(0, 6, 35)),
    ])
    trib2 = np.column_stack([
        np.linspace(152.0, 186.0, 35),
        14.0 + 24.0 * np.linspace(0.0, 1.0, 35) ** 1.1 + 2.8 * np.cos(np.linspace(0, 5, 35)),
    ])

    # Steppe lakes / depressions (closed polygons)
    ang_c = np.linspace(0.0, 2.0 * np.pi, 48)
    lake1 = np.column_stack([
        52.0 + 15.0 * np.cos(ang_c) + 3.0 * np.sin(2 * ang_c),
        112.0 + 7.5 * np.sin(ang_c),
    ])
    lake2 = np.column_stack([
        184.0 + 13.0 * np.cos(ang_c),
        118.0 + 6.5 * np.sin(ang_c) + 2.0 * np.cos(2 * ang_c),
    ])

    # Steppe boundary polygon
    steppe_poly = np.array([
        [8.0, 14.0], [232.0, 14.0], [232.0, 146.0], [8.0, 146.0], [8.0, 14.0]
    ], dtype=float)

    # Inclined ground-track across the Baikonur steppe (SW -> NE pass)
    s_vals = np.linspace(0.0, 1.0, 420)
    track_x = -10.0 + 260.0 * s_vals
    track_y = 22.0 + 116.0 * s_vals + 9.5 * np.sin(1.4 * np.pi * s_vals)
    track = np.column_stack([track_x, track_y])

    swath_half_w = 22.0
    dx = np.gradient(track_x)
    dy = np.gradient(track_y)
    norm = np.hypot(dx, dy) + 1e-9
    nx = -dy / norm
    ny = dx / norm

    left_edge = np.column_stack([track_x + swath_half_w * nx, track_y + swath_half_w * ny])
    right_edge = np.column_stack([track_x - swath_half_w * nx, track_y - swath_half_w * ny])
    swath_ribbon = np.vstack([left_edge, right_edge[::-1]])

    # Sample steppe points (slight preference near corridors & plains)
    n_pts = MAX_DRAW
    px = rng.uniform(12.0, 228.0, size=n_pts)
    py = rng.uniform(18.0, 142.0, size=n_pts)
    pts = np.column_stack([px, py])

    diff_x = pts[:, 0:1] - track_x[None, :]
    diff_y = pts[:, 1:2] - track_y[None, :]
    dist_to_track = np.min(np.hypot(diff_x, diff_y), axis=1)

    extra_geo = {
        "GX": GX, "GY": GY, "relief": relief,
        "trib1": trib1, "trib2": trib2,
        "lake1": lake1, "lake2": lake2,
    }
    return (
        steppe_poly, river, track, left_edge, right_edge, swath_ribbon,
        pts, dist_to_track, sx_max, sy_max, extra_geo,
    )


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
    (
        steppe_poly, river, track, left_edge, right_edge, swath_ribbon,
        pts, dist_to_track, sx_max, sy_max, extra_geo,
    ) = build_steppe_and_swath(seed=18)

    bg_rings = load_optional_bg_json(BG_JSON, sx_max, sy_max)

    n_all = len(pts)
    x0, y0, x1, y1 = 0.0, 0.0, sx_max, sy_max
    pad = 0.04
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    x0 -= dx; x1 += dx; y0 -= dy; y1 += dy

    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2.0
        x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2.0
        y0 -= d; y1 += d

    anchor = np.array([120.0, 80.0])
    ping_dist = np.hypot(pts[:, 0] - anchor[0], pts[:, 1] - anchor[1])
    rmax = max(np.hypot(cx - anchor[0], cy - anchor[1]) for cx in (x0, x1) for cy in (y0, y1))

    base_c = np.array(to_rgb("#b9c4f2"))
    pink_c = np.array(to_rgb(PINK))

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_PASS0, T_PASS1 = R + 0.3, R + 11.5
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    # Steppe terrain shading & elevation contours
    steppe_bg = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#0c0920", alpha=0.45, zorder=0)
    ax.add_patch(steppe_bg)

    surf_im = ax.imshow(
        np.clip((extra_geo["relief"] + 1.0) * 0.5, 0.0, 1.0),
        extent=(0.0, sx_max, 0.0, sy_max),
        origin="lower",
        cmap=TERRAIN_CMAP,
        alpha=0.0,
        interpolation="bilinear",
        zorder=0,
    )
    contour_set = ax.contour(
        extra_geo["GX"], extra_geo["GY"], extra_geo["relief"],
        levels=6, colors="#ffffff", linewidths=0.75, linestyles="-", alpha=0.0, zorder=1,
    )

    for gx_line in np.arange(40.0, 220.0, 40.0):
        ax.plot([gx_line, gx_line], [y0, y1], color="#1d2247", lw=0.6, ls=":", alpha=0.55, zorder=1)
    for gy_line in np.arange(30.0, 150.0, 30.0):
        ax.plot([x0, x1], [gy_line, gy_line], color="#1d2247", lw=0.6, ls=":", alpha=0.55, zorder=1)

    # Optional external JSON background rings/lines
    ext_lines = []
    for ring in bg_rings:
        (ln,) = ax.plot(ring[:, 0], ring[:, 1], color="#6474b8", lw=1.1, alpha=0.0, zorder=1)
        ext_lines.append(ln)

    # Syr Darya river, tributaries & steppe basins
    (riv_line,) = ax.plot(river[:, 0], river[:, 1], color="#3b5bdb", lw=1.6, alpha=0.0, zorder=1)
    (trib1_line,) = ax.plot(extra_geo["trib1"][:, 0], extra_geo["trib1"][:, 1], color="#364fc7", lw=0.95, alpha=0.0, zorder=1)
    (trib2_line,) = ax.plot(extra_geo["trib2"][:, 0], extra_geo["trib2"][:, 1], color="#364fc7", lw=0.95, alpha=0.0, zorder=1)
    lake1_patch = plt.Polygon(extra_geo["lake1"], closed=True, facecolor="#1c2a6b", edgecolor="#4c6ef5", lw=0.9, alpha=0.0, zorder=1)
    lake2_patch = plt.Polygon(extra_geo["lake2"], closed=True, facecolor="#1c2a6b", edgecolor="#4c6ef5", lw=0.9, alpha=0.0, zorder=1)
    ax.add_patch(lake1_patch)
    ax.add_patch(lake2_patch)

    # Full ground-track & swath boundaries + active swept swath
    (track_ghost,) = ax.plot(track[:, 0], track[:, 1], color="#6c78b8", lw=1.1, ls="--", alpha=0.0, zorder=2)
    (edge_l_line,) = ax.plot(left_edge[:, 0], left_edge[:, 1], color=TEAL, lw=1.0, ls=":", alpha=0.0, zorder=2)
    (edge_r_line,) = ax.plot(right_edge[:, 0], right_edge[:, 1], color=TEAL, lw=1.0, ls=":", alpha=0.0, zorder=2)

    swath_poly = plt.Polygon(swath_ribbon[:2], closed=True, facecolor="#7b5cff", edgecolor="none", alpha=0.0, zorder=2)
    ax.add_patch(swath_poly)

    (active_glow,) = ax.plot([], [], color=PINK, lw=7.0, alpha=0.0, zorder=4)
    (active_track,) = ax.plot([], [], color="#e9d5ff", lw=2.2, alpha=0.0, zorder=5)

    sc = ax.scatter(
        pts[:, 0], pts[:, 1],
        s=np.full(n_all, 10.0, dtype=float),
        c=np.zeros((n_all, 4)),
        linewidths=0,
        zorder=3,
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
    (sat_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    sat_dot = ax.scatter([track[0, 0]], [track[0, 1]], s=30, c="#ffffff", alpha=0, zorder=9)
    sat_txt = ax.annotate(
        "",
        (track[0, 0], track[0, 1]),
        xytext=(12, 12),
        textcoords="offset points",
        ha="left",
        color="#ffffff",
        size=9.5,
        weight="bold",
        alpha=0,
        zorder=9,
    )

    title = fig.text(
        0.06, 0.93, f"Ground-Track Swath · {PLACE}",
        color="white", size=21, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Satellite nadir pass & observation swath across the steppe",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, f"Ping  →  {PLACE} (45.96°N, 63.30°E)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Satellite Ground-Track Swath | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Alexander Borodin, In the Steppes of Central Asia",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Track proximity", color=TXT, size=11, va="center")
    fig.text(0.232, ly, "far", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.240, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.398, ly, "near", color=TXT, size=11, va="center")
    swath_txt = fig.text(0.455, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    m_track = len(track)
    d_scale = 34.0

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        base_geo = ss(0.1, 1.3, t)
        surf_im.set_alpha(0.55 * base_geo)
        contour_set.set_alpha(0.45 * base_geo)
        for ln in ext_lines:
            ln.set_alpha(0.50 * base_geo)

        riv_line.set_alpha(0.52 * base_geo)
        trib1_line.set_alpha(0.34 * base_geo)
        trib2_line.set_alpha(0.34 * base_geo)
        lake1_patch.set_alpha(0.42 * base_geo)
        lake2_patch.set_alpha(0.42 * base_geo)

        track_ghost.set_alpha(0.35 * base_geo)
        edge_l_line.set_alpha(0.25 * base_geo)
        edge_r_line.set_alpha(0.25 * base_geo)

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        pass_p = ss(T_PASS0, T_PASS1, t)
        k_idx = max(2, int(round(pass_p * (m_track - 1))))

        dist_swept = np.min(
            np.hypot(pts[:, 0:1] - track[:k_idx + 1, 0][None, :], pts[:, 1:2] - track[:k_idx + 1, 1][None, :]),
            axis=1,
        )
        prox = np.clip(1.0 - dist_swept / d_scale, 0.0, 1.0)
        cmap_rgb = CMAP(prox ** 0.75)[:, :3]

        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax))
        front = np.exp(-(((r - ping_dist) / (0.03 * rmax)) ** 2)) if R else np.zeros(n_all)

        w_prox = ss(T_PASS0, T_PASS1, t)
        col_base = base_c[None, :] * (1.0 - w_prox) + cmap_rgb * w_prox
        col = col_base * (1.0 - front[:, None]) + pink_c[None, :] * front[:, None]

        sz_arr = 8.0 + (2.5 + 8.5 * prox) * w_prox + 1.5 * beat * front
        a = np.clip(reveal * (0.30 + 0.65 * prox * w_prox + 0.30 * (1.0 - w_prox)) + 0.45 * front * reveal, 0, 1)
        sc.set_sizes(sz_arr)
        sc.set_facecolors(np.c_[col, a])

        n_in_swath = int(np.sum(dist_swept <= 22.0))
        counter.set_text(f"{n_in_swath:,} in swath")

        pass_a = ss(T_PASS0 - 0.2, T_PASS0 + 0.9, t)
        if k_idx >= 2:
            ribbon_sub = np.vstack([left_edge[:k_idx + 1], right_edge[:k_idx + 1][::-1]])
            swath_poly.set_xy(ribbon_sub)
            swath_poly.set_alpha(0.14 * pass_a * (0.88 + 0.12 * beat))

            active_glow.set_data(track[:k_idx + 1, 0], track[:k_idx + 1, 1])
            active_glow.set_alpha(0.24 * pass_a * (0.75 + 0.25 * beat))
            active_track.set_data(track[:k_idx + 1, 0], track[:k_idx + 1, 1])
            active_track.set_alpha(0.92 * pass_a)

        sat_x, sat_y = track[min(k_idx, m_track - 1)]
        rp = rad0 * (1 + 0.55 * beat)
        sat_ring.set_data(sat_x + rp * np.cos(th), sat_y + rp * np.sin(th))
        sat_ring.set_alpha(pass_a * (0.5 + 0.5 * beat))
        sat_dot.set_offsets([[sat_x, sat_y]])
        sat_dot.set_alpha(pass_a)
        sat_txt.set_position((sat_x, sat_y))
        sat_txt.set_text(f"Nadir  {pass_p * 100:3.0f}%")
        sat_txt.set_alpha(pass_a)

        if t >= T_PASS0 - 0.1:
            bw_txt.set_text(f"Ground-track sweep · {pass_p * 100:3.0f}% across steppe")
            bw_txt.set_alpha(ss(T_PASS0 - 0.3, T_PASS0 + 0.5, t))
            swath_txt.set_text(f"·  swath width 44 km")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_PASS0 + 0.55 * (T_PASS1 - T_PASS0)
        frame(t)
        fig.savefig("door18_baikonur_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door18_baikonur_still.png (t={t}s, {n_all:,} samples)")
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
