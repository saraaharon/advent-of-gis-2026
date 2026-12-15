"""
#AdventOfGIS | Door 19: Elevation Transect Profile | Denali, Alaska
Same layout as doors 4-18 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models an elevation transect profile across the Denali massif (~63.07° N, 151.01° W):
a transect line sweeps across glacial valleys, ridges, and the high summit while a live
elevation profile traces altitude along the transect, coloring sample points by elevation.
Optional DEM (.tif/.tiff) or GeoJSON/JSON backdrop is supported if placed beside the script.

Usage:
  python 19.py --still        # preview PNG
  python 19.py --still=11.0   # preview at t = 11.0 s
  python 19.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg (optional: rasterio for GeoTIFF DEM).
"""
import json, os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# ---------------------------------------------------------------- config
DOOR_NUM = 19
PLACE = "Denali, Alaska"
WHAT = "Alpine elevation transect & relief profile"
DEM_FILE = "denali_dem.tif"
BG_JSON = "denali.json"
AUDIO = "Largo_New_World.mp3"
AUDIO_START = "00:01:38"
OUT = f"door{DOOR_NUM:02d}_denali_transect.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
MAX_DRAW = 2400
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "denali_elev", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- optional data helpers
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

    return [
        np.column_stack([ox + (r[:, 0] - x_min) * scale, oy + (r[:, 1] - y_min) * scale])
        for r in raw_rings
    ]


def eval_synthetic_elevation(x, y):
    """
    Returns realistic-looking alpine elevation in metres (~600 m valley floor up to ~6,190 m summit)
    with a primary Denali massif peak, secondary ridge, and glacial trough.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Main Denali summit around (138, 92) in local km domain [0..240] x [0..160]
    d_main = ((x - 138.0) / 42.0) ** 2 + ((y - 92.0) / 34.0) ** 2
    main_peak = 4550.0 * np.exp(-1.35 * d_main)

    # Secondary southwestern massif / Foraker-style ridge around (76, 62)
    d_sub = ((x - 76.0) / 36.0) ** 2 + ((y - 62.0) / 28.0) ** 2
    sub_peak = 2450.0 * np.exp(-1.5 * d_sub)

    # Glacial valley trench running roughly along a diagonal
    valley_dist = np.abs(0.55 * (x - 40.0) - (y - 38.0))
    glacial_carve = -720.0 * np.exp(-((valley_dist / 14.0) ** 2))

    # Multi-scale alpine ridges
    ridges = (
        420.0 * np.sin(x * 0.055 + 0.3) * np.cos(y * 0.065 - 0.4)
        + 210.0 * np.cos((x + y) * 0.095)
        + 110.0 * np.sin(x * 0.17) * np.sin(y * 0.15)
    )

    elev = 950.0 + main_peak + sub_peak + glacial_carve + ridges
    return np.clip(elev, 450.0, 6190.0)


def build_denali_transect(seed=19, dem_path=DEM_FILE):
    """
    Builds Denali elevation grid, sample points along/around the massif, and a sweep transect
    from southwest valley to northeast ridge crossing the high massif.
    """
    rng = np.random.default_rng(seed)
    sx_max, sy_max = 240.0, 160.0

    gx = np.linspace(0.0, sx_max, 150)
    gy = np.linspace(0.0, sy_max, 110)
    GX, GY = np.meshgrid(gx, gy)

    dem_loaded = False
    if dem_path and os.path.exists(dem_path):
        try:
            import rasterio
            with rasterio.open(dem_path) as src:
                arr = src.read(1, masked=True).filled(np.nan).astype(float)
                valid = np.isfinite(arr)
                if np.any(valid):
                    vmin, vmax = np.nanpercentile(arr[valid], [2, 99.5])
                    norm_arr = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
                    # Resample to GX, GY grid
                    yy = np.clip(((1.0 - GY / sy_max) * (arr.shape[0] - 1)).astype(int), 0, arr.shape[0] - 1)
                    xx = np.clip(((GX / sx_max) * (arr.shape[1] - 1)).astype(int), 0, arr.shape[1] - 1)
                    elev_grid = 500.0 + 5690.0 * norm_arr[yy, xx]
                    dem_loaded = True
        except Exception:
            dem_loaded = False

    if not dem_loaded:
        elev_grid = eval_synthetic_elevation(GX, GY)

    # Transect line across the massif (SW -> NE)
    n_tr = 360
    u_tr = np.linspace(0.0, 1.0, n_tr)
    tr_x = 18.0 + 204.0 * u_tr
    tr_y = 32.0 + 96.0 * u_tr + 10.0 * np.sin(1.2 * np.pi * u_tr)
    transect = np.column_stack([tr_x, tr_y])

    if dem_loaded:
        ix = np.clip(((transect[:, 0] / sx_max) * (elev_grid.shape[1] - 1)).astype(int), 0, elev_grid.shape[1] - 1)
        iy = np.clip(((transect[:, 1] / sy_max) * (elev_grid.shape[0] - 1)).astype(int), 0, elev_grid.shape[0] - 1)
        tr_elev = elev_grid[iy, ix]
    else:
        tr_elev = eval_synthetic_elevation(transect[:, 0], transect[:, 1])

    # Sample points across the massif domain
    n_pts = MAX_DRAW
    px = rng.uniform(10.0, 230.0, size=n_pts)
    py = rng.uniform(12.0, 148.0, size=n_pts)
    pts = np.column_stack([px, py])

    if dem_loaded:
        six = np.clip(((pts[:, 0] / sx_max) * (elev_grid.shape[1] - 1)).astype(int), 0, elev_grid.shape[1] - 1)
        siy = np.clip(((pts[:, 1] / sy_max) * (elev_grid.shape[0] - 1)).astype(int), 0, elev_grid.shape[0] - 1)
        pt_elev = elev_grid[siy, six]
    else:
        pt_elev = eval_synthetic_elevation(pts[:, 0], pts[:, 1])

    # Summit anchor
    summit_idx = int(np.argmax(tr_elev))
    anchor = transect[summit_idx].copy()

    return GX, GY, elev_grid, transect, tr_elev, pts, pt_elev, anchor, sx_max, sy_max, dem_loaded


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
    GX, GY, elev_grid, transect, tr_elev, pts, pt_elev, anchor, sx_max, sy_max, dem_loaded = build_denali_transect(seed=19)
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

    ping_dist = np.hypot(pts[:, 0] - anchor[0], pts[:, 1] - anchor[1])
    rmax = max(np.hypot(cx - anchor[0], cy - anchor[1]) for cx in (x0, x1) for cy in (y0, y1))

    emin = float(np.min(elev_grid))
    emax = float(np.max(elev_grid))
    e_norm_pts = np.clip((pt_elev - emin) / max(emax - emin, 1e-6), 0.0, 1.0)
    cmap_rgb = CMAP(e_norm_pts)[:, :3]
    base_c = np.array(to_rgb("#b9c4f2"))
    pink_c = np.array(to_rgb(PINK))

    # Map transect elevation onto a compact inset profile band along the lower part of the map
    prof_y_base = y0 + 0.06 * (y1 - y0)
    prof_y_amp = 0.22 * (y1 - y0)
    tr_prof_y = prof_y_base + prof_y_amp * np.clip((tr_elev - emin) / max(emax - emin, 1e-6), 0.0, 1.0)

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_SWEEP0, T_SWEEP1 = R + 0.3, R + 11.5
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    # Elevation shading & white topographic contours
    elev_norm_grid = np.clip((elev_grid - emin) / max(emax - emin, 1e-6), 0.0, 1.0)
    surf_im = ax.imshow(
        elev_norm_grid,
        extent=(0.0, sx_max, 0.0, sy_max),
        origin="lower",
        cmap=CMAP,
        alpha=0.0,
        interpolation="bilinear",
        zorder=0,
    )
    contour_set = ax.contour(
        GX, GY, elev_grid,
        levels=8, colors="#ffffff", linewidths=0.75, linestyles="-", alpha=0.0, zorder=1,
    )

    ext_lines = []
    for ring in bg_rings:
        (ln,) = ax.plot(ring[:, 0], ring[:, 1], color="#ffffff", lw=1.0, alpha=0.0, zorder=1)
        ext_lines.append(ln)

    # Full transect line (faint guide) + active swept transect + live elevation profile
    (tr_guide,) = ax.plot(transect[:, 0], transect[:, 1], color="#d8e2ff", lw=1.1, ls="--", alpha=0.0, zorder=2)
    (tr_glow,) = ax.plot([], [], color=PINK, lw=7.0, alpha=0.0, zorder=4)
    (tr_active,) = ax.plot([], [], color="#ffffff", lw=2.2, alpha=0.0, zorder=5)

    (prof_base_line,) = ax.plot(
        [transect[0, 0], transect[-1, 0]], [prof_y_base, prof_y_base],
        color="#ffffff", lw=0.8, ls=":", alpha=0.0, zorder=4,
    )
    (prof_line,) = ax.plot([], [], color=GOLD, lw=2.2, alpha=0.0, zorder=6)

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
    (cur_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    cur_dot = ax.scatter([transect[0, 0]], [transect[0, 1]], s=30, c="#ffffff", alpha=0, zorder=9)
    cur_txt = ax.annotate(
        "",
        (transect[0, 0], transect[0, 1]),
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
        0.06, 0.93, f"Elevation Transect · {PLACE}",
        color="white", size=21, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Cross-section relief profile & altitude distribution",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, f"Ping  →  {PLACE} (63.07°N, 151.01°W)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Elevation Transect Profile | {AUTHOR}",
        color=TXT, size=8,
    )
    src_label = f"DEM ({os.path.basename(dem_path)})" if dem_loaded else "synthetic alpine relief model"
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({src_label})  |  Music: Antonín Dvořák, Largo (Symphony No. 9)",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Elevation", color=TXT, size=11, va="center")
    fig.text(0.228, ly, f"{int(round(emin / 100) * 100):,} m", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.236, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.395, ly, f"{int(round(emax / 100) * 100):,} m", color=TXT, size=11, va="center")
    peak_txt = fig.text(0.495, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    m_tr = len(transect)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        base_geo = ss(0.1, 1.3, t)
        surf_im.set_alpha(0.22 * base_geo)
        contour_set.set_alpha(0.34 * base_geo)
        for ln in ext_lines:
            ln.set_alpha(0.45 * base_geo)
        tr_guide.set_alpha(0.40 * base_geo)
        prof_base_line.set_alpha(0.35 * base_geo)

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        sweep_p = ss(T_SWEEP0, T_SWEEP1, t)
        k_idx = max(2, int(round(sweep_p * (m_tr - 1))))

        # Proximity of points to the swept transect portion
        dist_tr = np.min(
            np.hypot(pts[:, 0:1] - transect[:k_idx + 1, 0][None, :], pts[:, 1:2] - transect[:k_idx + 1, 1][None, :]),
            axis=1,
        )
        prox = np.clip(1.0 - dist_tr / 32.0, 0.0, 1.0)

        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax))
        front = np.exp(-(((r - ping_dist) / (0.03 * rmax)) ** 2)) if R else np.zeros(n_all)

        w_elev = ss(T_SWEEP0, T_SWEEP1, t)
        col_base = base_c[None, :] * (1.0 - w_elev) + cmap_rgb * w_elev
        col = col_base * (1.0 - front[:, None]) + pink_c[None, :] * front[:, None]

        sz_arr = 8.0 + (2.0 + 7.5 * prox) * w_elev + 1.5 * beat * front
        a = np.clip(reveal * (0.28 + 0.65 * prox * w_elev + 0.25 * (1.0 - w_elev)) + 0.45 * front * reveal, 0, 1)
        sc.set_sizes(sz_arr)
        sc.set_facecolors(np.c_[col, a])

        cur_elev = float(tr_elev[min(k_idx, m_tr - 1)])
        counter.set_text(f"{cur_elev:,.0f} m")

        sweep_a = ss(T_SWEEP0 - 0.2, T_SWEEP0 + 0.9, t)
        if k_idx >= 2:
            tr_glow.set_data(transect[:k_idx + 1, 0], transect[:k_idx + 1, 1])
            tr_glow.set_alpha(0.24 * sweep_a * (0.75 + 0.25 * beat))
            tr_active.set_data(transect[:k_idx + 1, 0], transect[:k_idx + 1, 1])
            tr_active.set_alpha(0.92 * sweep_a)

            prof_line.set_data(transect[:k_idx + 1, 0], tr_prof_y[:k_idx + 1])
            prof_line.set_alpha(0.92 * sweep_a)

        cx, cy = transect[min(k_idx, m_tr - 1)]
        rp = rad0 * (1 + 0.55 * beat)
        cur_ring.set_data(cx + rp * np.cos(th), cy + rp * np.sin(th))
        cur_ring.set_alpha(sweep_a * (0.5 + 0.5 * beat))
        cur_dot.set_offsets([[cx, cy]])
        cur_dot.set_alpha(sweep_a)
        cur_txt.set_position((cx, cy))
        cur_txt.set_text(f"{cur_elev:,.0f} m")
        cur_txt.set_alpha(sweep_a)

        if t >= T_SWEEP0 - 0.1:
            bw_txt.set_text(f"Transect sweep · {sweep_p * 100:3.0f}% across massif")
            bw_txt.set_alpha(ss(T_SWEEP0 - 0.3, T_SWEEP0 + 0.5, t))
            peak_txt.set_text(f"·  max {emax:,.0f} m")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_SWEEP0 + 0.55 * (T_SWEEP1 - T_SWEEP0)
        frame(t)
        fig.savefig("door19_denali_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door19_denali_still.png (t={t}s, {n_all:,} samples, dem={dem_loaded})")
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
