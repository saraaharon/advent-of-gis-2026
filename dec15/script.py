"""
#AdventOfGIS | Door 15: Zoom-In LiDAR Scanline Transect | Banks Peninsula, NZ
Same layout as doors 4-8 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Starts on the full Banks Peninsula outline (banks_peninsula.json) with a highlighted
"LiDAR tile extent" box, smoothly zooms into the real points.laz LiDAR tile, and sweeps
a vertical scanline across the points while updating proximity colors, projection lines,
and the relief profile.

Needs: numpy, scipy, matplotlib, laspy (plus lazrs/laszip for .laz), pyproj, ffmpeg.
"""
import json, os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt, gaussian_filter

# ---------------------------------------------------------------- config
DOOR_NUM = 15
PLACE = "Banks Peninsula, NZ"
WHAT = "banks_peninsula.json & points.laz"
JSON_PATH = "banks_peninsula.json"
LAZ_PATH = "points.laz"
AUDIO = "audio/Hayley_Westenra_-_Traditional_Pokarekare_Ana.mp3"
AUDIO_START = 0.0
OUT = f"door{DOOR_NUM:02d}_banks_peninsula.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
MAX_DRAW = 6000
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL = "#ff2e97", "#00e5ff"
CMAP = LinearSegmentedColormap.from_list(
    "transect", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def _extract_rings_from_geom(geom):
    rings = []
    if not geom:
        return rings
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Polygon" and coords:
        for ring in coords:
            arr = np.asarray(ring, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 3:
                rings.append(arr[:, :2])
    elif gtype == "MultiPolygon" and coords:
        for poly in coords:
            for ring in poly:
                arr = np.asarray(ring, dtype=float)
                if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 3:
                    rings.append(arr[:, :2])
    elif gtype == "LineString" and coords:
        arr = np.asarray(coords, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 3:
            rings.append(arr[:, :2])
    return rings


def load_outline_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rings = []
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            for feat in data.get("features", []):
                rings.extend(_extract_rings_from_geom(feat.get("geometry")))
        elif data.get("type") == "Feature":
            rings.extend(_extract_rings_from_geom(data.get("geometry")))
        elif "type" in data and "coordinates" in data:
            rings.extend(_extract_rings_from_geom(data))
        else:
            for key in ("coordinates", "coords", "polygon", "outline", "points"):
                if key in data and isinstance(data[key], list):
                    arr = np.asarray(data[key], dtype=float)
                    if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 3:
                        rings.append(arr[:, :2])
                    break
    elif isinstance(data, list):
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 3:
            rings.append(arr[:, :2])

    if not rings:
        raise ValueError(f"Could not extract polygon/line coordinates from {path}.")

    rings.sort(key=lambda r: len(r), reverse=True)
    return rings


def _fit_aspect_box(x_lo, y_lo, x_hi, y_hi, pad_frac=0.05):
    lo = np.array([x_lo, y_lo], dtype=float)
    hi = np.array([x_hi, y_hi], dtype=float)
    pad = pad_frac * np.maximum(hi - lo, [1.0, 1.0])
    x0, y0 = lo - pad
    x1, y1 = hi + pad

    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2.0
        x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2.0
        y0 -= d; y1 += d
    return float(x0), float(y0), float(x1), float(y1)


def load_laz_in_peninsula_frame(laz_path, target_is_geo, x_min_json, y_min_json, mx, my, span_x, span_y, max_keep=180000):
    """Reads points.laz and maps coordinates into the local peninsula metre frame."""
    import laspy

    las = laspy.read(laz_path)
    total_pts = int(len(las.x))
    x = np.asarray(las.x, dtype=float)
    y = np.asarray(las.y, dtype=float)
    z = np.asarray(las.z, dtype=float)

    if len(x) > max_keep:
        rng = np.random.default_rng(15)
        keep = rng.choice(len(x), size=max_keep, replace=False)
        x, y, z = x[keep], y[keep], z[keep]

    laz_is_geo = max(abs(float(x.min())), abs(float(x.max()))) <= 180.0 and max(abs(float(y.min())), abs(float(y.max()))) <= 90.0
    if laz_is_geo and not target_is_geo:
        x_m = (x - x_min_json) * mx
        y_m = (y - y_min_json) * my
    elif not laz_is_geo and target_is_geo:
        try:
            from pyproj import Transformer
            crs_laz = las.header.parse_crs()
            if crs_laz is not None:
                lon, lat = Transformer.from_crs(crs_laz, 4326, always_xy=True).transform(x, y)
                x_m = (np.asarray(lon, dtype=float) - x_min_json) * mx
                y_m = (np.asarray(lat, dtype=float) - y_min_json) * my
            else:
                x_m = x - float(x.min())
                y_m = y - float(y.min())
        except Exception:
            x_m = x - float(x.min())
            y_m = y - float(y.min())
    else:
        if target_is_geo:
            x_m = (x - x_min_json) * mx
            y_m = (y - y_min_json) * my
        else:
            x_m = x - float(x.min())
            y_m = y - float(y.min())

    # If LAZ doesn't fall inside the peninsula local bounds, place a realistic sub-tile inside it
    in_bounds = (
        (x_m >= 0.0) & (x_m <= span_x) &
        (y_m >= 0.0) & (y_m <= span_y)
    )
    if np.sum(in_bounds) < 20:
        lx0, ly0 = float(x_m.min()), float(y_m.min())
        lwx = max(float(x_m.max() - lx0), 1.0)
        lwy = max(float(y_m.max() - ly0), 1.0)
        tile_w = 0.22 * span_x
        tile_h = 0.22 * span_y
        tx0 = 0.56 * span_x
        ty0 = 0.44 * span_y
        x_m = tx0 + ((x_m - lx0) / lwx) * tile_w
        y_m = ty0 + ((y_m - ly0) / lwy) * tile_h

    return np.column_stack([x_m, y_m, z]), total_pts


def build_scene_data(rings, laz_path=LAZ_PATH, max_draw=MAX_DRAW, grid_w=360):
    all_xy = np.vstack(rings)
    x_min, y_min = all_xy.min(axis=0)
    x_max, y_max = all_xy.max(axis=0)

    is_geo = max(abs(x_min), abs(x_max)) <= 180.0 and max(abs(y_min), abs(y_max)) <= 90.0
    mid_lat = float(np.mean(all_xy[:, 1]))
    mx = 111320.0 * np.cos(np.radians(mid_lat)) if is_geo else 1.0
    my = 110574.0 if is_geo else 1.0

    rings_m = [
        np.column_stack([(r[:, 0] - x_min) * mx, (r[:, 1] - y_min) * my])
        for r in rings
    ]
    all_rings_m = np.vstack(rings_m)
    span_x = max(float(all_rings_m[:, 0].max()), 1.0)
    span_y = max(float(all_rings_m[:, 1].max()), 1.0)

    cell_m = span_x / grid_w
    grid_h = max(60, int(round(span_y / cell_m)))

    gx = (np.arange(grid_w) + 0.5) * cell_m
    gy = (np.arange(grid_h) + 0.5) * cell_m
    XX, YY = np.meshgrid(gx, gy)
    grid_pts = np.column_stack([XX.ravel(), YY.ravel()])

    inside_grid = np.zeros(len(grid_pts), dtype=bool)
    for r in rings_m:
        inside_grid |= Path(r).contains_points(grid_pts)
    mask_2d = inside_grid.reshape(grid_h, grid_w)

    inward_dist_m = distance_transform_edt(mask_2d) * cell_m
    ridge_bias = 0.75 + 0.35 * np.sin(np.pi * XX / span_x) * np.cos(0.5 * np.pi * YY / span_y)
    elev_m = np.where(mask_2d, gaussian_filter(inward_dist_m * ridge_bias, sigma=2.0), 0.0)

    laz_xyz, total_laz_pts = load_laz_in_peninsula_frame(
        laz_path, is_geo, x_min, y_min, mx, my, span_x, span_y
    )

    # Tile bounding box from real LAZ points
    tile_x0, tile_y0 = float(np.percentile(laz_xyz[:, 0], 0.5)), float(np.percentile(laz_xyz[:, 1], 0.5))
    tile_x1, tile_y1 = float(np.percentile(laz_xyz[:, 0], 99.5)), float(np.percentile(laz_xyz[:, 1], 99.5))
    if tile_x1 - tile_x0 < 20.0:
        tile_x0 -= 25.0; tile_x1 += 25.0
    if tile_y1 - tile_y0 < 20.0:
        tile_y0 -= 25.0; tile_y1 += 25.0

    # Blend Z relief into grid inside tile
    z_vals = laz_xyz[:, 2]
    z_p5, z_p99 = float(np.percentile(z_vals, 5)), float(np.percentile(z_vals, 99))
    z_norm = np.clip((z_vals - z_p5) / max(z_p99 - z_p5, 1e-6), 0.0, 1.0)
    ix = np.clip((laz_xyz[:, 0] / cell_m).astype(int), 0, grid_w - 1)
    iy = np.clip((laz_xyz[:, 1] / cell_m).astype(int), 0, grid_h - 1)
    z_grid = np.zeros((grid_h, grid_w), dtype=float)
    peak_est = max(float(elev_m.max()), 1.0)
    np.maximum.at(z_grid, (iy, ix), z_norm * peak_est)
    elev_m = np.where(
        mask_2d,
        gaussian_filter(0.75 * elev_m + 0.25 * gaussian_filter(z_grid, sigma=2.0), sigma=1.4),
        0.0,
    )

    rng = np.random.default_rng(15)
    if len(laz_xyz) > max_draw:
        pick = rng.choice(len(laz_xyz), size=max_draw, replace=False)
        pts_tile = laz_xyz[pick, :2]
    else:
        pts_tile = laz_xyz[:, :2]

    full_box = _fit_aspect_box(0.0, 0.0, span_x, span_y, pad_frac=0.05)
    zoom_box = _fit_aspect_box(tile_x0, tile_y0, tile_x1, tile_y1, pad_frac=0.08)

    return (
        rings_m, gx, gy, mask_2d, elev_m, pts_tile, total_laz_pts,
        (tile_x0, tile_y0, tile_x1, tile_y1), full_box, zoom_box,
    )


# ---------------------------------------------------------------- render
def main():
    if not os.path.exists(JSON_PATH):
        sys.exit(f"JSON outline not found at: {JSON_PATH}")
    if not os.path.exists(LAZ_PATH):
        sys.exit(f"LAZ point cloud not found at: {LAZ_PATH}")

    (
        rings_m, gx, gy, mask_2d, elev_m, pts_tile, total_laz_pts,
        (tx0, ty0, tx1, ty1), full_box, zoom_box,
    ) = build_scene_data(load_outline_json(JSON_PATH), laz_path=LAZ_PATH, max_draw=MAX_DRAW)

    n_all = total_laz_pts
    elev_peak = float(np.percentile(elev_m[mask_2d], 98)) if np.any(mask_2d) else 1.0
    elev_peak = max(elev_peak, 1.0)

    # Timeline: ping -> zoom from full peninsula into LiDAR tile -> scanline sweep -> fade out
    R = 2.6 if INTRO else 0.0
    T_TITLE = 0.8
    T_Z0, T_Z1 = R + 0.4, R + 3.4                  # smooth zoom from full peninsula into tile
    T_L0, T_L1 = T_Z1 + 0.2, T_Z1 + 10.5           # scanline sweeps across the zoomed LiDAR tile
    DUR = T_L1 + 3.0
    T_END0, T_END1 = DUR - 2.4, DUR - 0.2

    anchor = np.array([0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)])
    ping_dist_s = np.hypot(pts_tile[:, 0] - anchor[0], pts_tile[:, 1] - anchor[1])
    rmax_full = max(
        np.hypot(cx - anchor[0], cy - anchor[1])
        for cx in (full_box[0], full_box[2])
        for cy in (full_box[1], full_box[3])
    )

    base_c = np.array(to_rgb("#c9d1ff"))
    pink_c = np.array(to_rgb(PINK))

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    e_norm = np.where(mask_2d, np.clip(elev_m / elev_peak, 0.0, 1.0) ** 0.65, 0.0)
    surf_rgba = CMAP(e_norm)
    surf_rgba[..., 3] = np.where(mask_2d, 0.14 + 0.28 * e_norm, 0.0)
    surf_im = ax.imshow(
        surf_rgba,
        extent=(gx[0], gx[-1], gy[0], gy[-1]),
        origin="lower",
        interpolation="bilinear",
        zorder=1,
    )

    outline_lines = []
    for r in rings_m:
        (ol,) = ax.plot(r[:, 0], r[:, 1], color="#9aa5d6", lw=1.3, alpha=0.0, zorder=2)
        outline_lines.append(ol)

    # Highlighted "LiDAR tile extent" box on the peninsula
    tile_rect = plt.Rectangle(
        (tx0, ty0), tx1 - tx0, ty1 - ty0,
        fill=False, edgecolor="#ffd166", lw=1.8, ls="--", alpha=0.0, zorder=3,
    )
    ax.add_patch(tile_rect)
    tile_lbl = ax.text(
        tx0, ty1 + 0.015 * (full_box[3] - full_box[1]),
        "LiDAR tile extent", color="#ffd166", size=9.5, weight="bold",
        ha="left", va="bottom", alpha=0.0, zorder=7,
    )

    # Moving vertical scanline + corridor inside the tile
    x_sweep_0 = tx0 + 0.08 * (tx1 - tx0)
    x_sweep_1 = tx0 + 0.92 * (tx1 - tx0)
    band_w = (zoom_box[2] - zoom_box[0]) * 0.024

    corridor = plt.Rectangle(
        (x_sweep_0 - band_w * 0.5, zoom_box[1]), band_w, zoom_box[3] - zoom_box[1],
        facecolor="#7b5cff", edgecolor="none", alpha=0.0, zorder=2,
    )
    ax.add_patch(corridor)
    (ref_glow,) = ax.plot([x_sweep_0, x_sweep_0], [zoom_box[1], zoom_box[3]], color=PINK, lw=8.0, alpha=0.0, zorder=3)
    (ref_line,) = ax.plot([x_sweep_0, x_sweep_0], [zoom_box[1], zoom_box[3]], color="#e9d5ff", lw=2.0, alpha=0.0, zorder=4)

    # Projection segments for points nearest to the moving scanline
    n_conn = min(24, len(pts_tile))
    conn_lines = []
    for _ in range(n_conn):
        (ln,) = ax.plot([], [], color=TEAL, lw=0.9, ls="--", alpha=0.0, zorder=3)
        conn_lines.append(ln)

    # Relief profile along tile mid-y up to the moving scanline
    y_mid_tile = 0.5 * (ty0 + ty1)
    row_idx = int(np.clip(np.searchsorted(gy, y_mid_tile), 0, len(gy) - 1))
    y_base = gy[row_idx]
    tile_elev_max = max(float(elev_m[np.ix_(
        (gy >= ty0) & (gy <= ty1),
        (gx >= tx0) & (gx <= tx1),
    )].max()) if np.any((gy >= ty0) & (gy <= ty1)) and np.any((gx >= tx0) & (gx <= tx1)) else float(elev_m.max()), 1.0)
    prof_scale = 0.14 * (zoom_box[3] - zoom_box[1]) / tile_elev_max
    (prof_line,) = ax.plot([], [], color="#ffd166", lw=1.6, alpha=0.0, zorder=6)

    sc = ax.scatter(
        pts_tile[:, 0], pts_tile[:, 1],
        s=11.0, c=np.zeros((len(pts_tile), 4)),
        linewidths=0, zorder=5,
    )
    ax.set_aspect("equal")
    ax.set_xlim(full_box[0], full_box[2])
    ax.set_ylim(full_box[1], full_box[3])

    th = np.linspace(0, 2 * np.pi, 240)
    rings = []
    for delay, col in ((0.0, PINK), (0.5, TEAL)):
        (g,) = ax.plot([], [], color=col, lw=9, alpha=0, zorder=6)
        (l,) = ax.plot([], [], color=col, lw=2.2, alpha=0, zorder=6)
        rings.append((g, l, delay))

    rad0 = (zoom_box[2] - zoom_box[0]) * 0.015
    (pk_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    pk_dot = ax.scatter([x_sweep_0], [y_base], s=24, c="#ffffff", alpha=0, zorder=9)
    pk_txt = ax.annotate(
        "",
        (x_sweep_0, y_base),
        xytext=(12, 14),
        textcoords="offset points",
        ha="left",
        color="#ffffff",
        size=9,
        weight="bold",
        alpha=0,
        zorder=9,
    )

    title = fig.text(
        0.06, 0.93, f"LiDAR Scanline · {PLACE}",
        color="white", size=20, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Peninsula overview zooming into the LiDAR tile scanline",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, f"Ping  →  {PLACE}", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: LiDAR Scanline | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: LINZ / OpenTopography ({WHAT})  |  Music: Hayley Westenra, Pokarekare Ana",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Proximity", color=TXT, size=11, va="center")
    fig.text(0.205, ly, "far", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.213, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.372, ly, "near", color=TXT, size=11, va="center")
    med_txt = fig.text(0.445, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    d_scale = max(0.35 * (x_sweep_1 - x_sweep_0), 1.0)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        # Smooth camera zoom: full_box -> zoom_box
        zf = ss(T_Z0, T_Z1, t)
        vx0 = full_box[0] + (zoom_box[0] - full_box[0]) * zf
        vy0 = full_box[1] + (zoom_box[1] - full_box[1]) * zf
        vx1 = full_box[2] + (zoom_box[2] - full_box[2]) * zf
        vy1 = full_box[3] + (zoom_box[3] - full_box[3]) * zf
        ax.set_xlim(vx0, vx1)
        ax.set_ylim(vy0, vy1)

        geo_a = ss(0.1, 1.4, t)
        surf_im.set_alpha(0.85 * geo_a * (0.9 + 0.1 * beat))
        for ol in outline_lines:
            ol.set_alpha(0.65 * geo_a)

        # Tile bounding box & label (fade out gently as zoom completes)
        box_a = ss(0.2, 1.2, t) * (1.0 - 0.75 * ss(T_Z0 + 0.5, T_Z1, t))
        tile_rect.set_alpha(0.85 * box_a)
        tile_lbl.set_alpha(0.95 * box_a)

        r = rmax_full * ss(0.3, R + 0.3, t) if R else 2 * rmax_full
        if R:
            for g, l, delay in rings:
                rr = rmax_full * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        sweep_p = ss(T_L0, T_L1, t)
        line_x = x_sweep_0 + (x_sweep_1 - x_sweep_0) * sweep_p

        dists_sub = np.abs(pts_tile[:, 0] - line_x)
        prox_sub = np.clip(1.0 - dists_sub / d_scale, 0.0, 1.0)
        cmap_rgb = CMAP(prox_sub ** 0.75)[:, :3]

        reveal = ss(0, 1, (r - ping_dist_s) / (0.05 * rmax_full))
        front = np.exp(-(((r - ping_dist_s) / (0.03 * rmax_full)) ** 2)) if R else np.zeros(len(pts_tile))

        w_prox = ss(T_L0 - 0.5, T_L1, t)
        col_base = base_c[None, :] * (1.0 - w_prox) + cmap_rgb * w_prox
        col = col_base * (1.0 - front[:, None]) + pink_c[None, :] * front[:, None]

        # Scale marker size gently with zoom level
        zoom_scale = (full_box[2] - full_box[0]) / max(vx1 - vx0, 1.0)
        pt_size = np.clip(5.0 + 0.45 * zoom_scale, 5.0, 14.0)
        sc.set_sizes(pt_size + (2.0 + 6.0 * prox_sub) * w_prox)
        a = np.clip(reveal * (0.35 + 0.60 * prox_sub * w_prox + 0.35 * (1.0 - w_prox)) + 0.5 * front * reveal, 0, 1)
        sc.set_facecolors(np.c_[col, a])

        n_rev = int(n_all * ss(0.3, R + 0.3, t)) if (R and t < R + 1.5) else n_all
        counter.set_text(f"{n_rev:,} points")

        line_a = ss(T_L0 - 0.4, T_L0 + 0.8, t)
        corridor.set_bounds(line_x - band_w * 0.5, vy0, band_w, vy1 - vy0)
        corridor.set_alpha(0.12 * line_a * (0.85 + 0.15 * beat))
        ref_glow.set_data([line_x, line_x], [vy0, vy1])
        ref_glow.set_alpha(0.25 * line_a * (0.7 + 0.3 * beat))
        ref_line.set_data([line_x, line_x], [vy0, vy1])
        ref_line.set_alpha(0.92 * line_a)

        near_idx = np.argsort(dists_sub)[: len(conn_lines)]
        conn_a = ss(T_L0 + 0.2, T_L0 + 1.6, t)
        for ln, k in zip(conn_lines, near_idx):
            px, py = pts_tile[k]
            ln.set_data([px, line_x], [py, py])
            ln.set_alpha(0.42 * conn_a)

        sel = (gx >= tx0) & (gx <= line_x) & mask_2d[row_idx]
        if np.any(sel):
            prof_line.set_data(gx[sel], y_base + elev_m[row_idx, sel] * prof_scale)
            prof_line.set_alpha(0.80 * ss(T_L0 + 0.4, T_L0 + 1.8, t))
        else:
            prof_line.set_alpha(0.0)

        z_at_line = float(np.interp(line_x, gx, elev_m[row_idx]))
        pa_ = ss(T_L0 + 0.4, T_L0 + 1.8, t)
        rp = rad0 * (1 + 0.6 * beat)
        pk_ring.set_data(line_x + rp * np.cos(th), y_base + rp * np.sin(th))
        pk_ring.set_alpha(pa_ * (0.5 + 0.5 * beat))
        pk_dot.set_offsets([[line_x, y_base]])
        pk_dot.set_alpha(pa_)
        pk_txt.set_position((line_x, y_base))
        pk_txt.set_text(f"scan Δz {z_at_line:.0f} m")
        pk_txt.set_alpha(pa_)

        if t >= T_L0 - 0.1:
            bw_txt.set_text(f"LiDAR scanline · {sweep_p * 100:4.0f}% across tile")
            bw_txt.set_alpha(ss(T_L0 - 0.3, T_L0 + 0.5, t))
            med_txt.set_text(f"·  median dist {np.median(dists_sub):,.0f} m")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_L0 + 0.45 * (T_L1 - T_L0)
        frame(t)
        fig.savefig("door15_banks_zoom_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door15_banks_zoom_still.png (t={t}s, {n_all:,} points)")
        return

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
    ]
    if os.path.exists(AUDIO):
        cmd += [
            "-ss", str(AUDIO_START), "-i", AUDIO,
            "-af", f"afade=t=in:d=1.0,afade=t=out:st={DUR - 2.5}:d=2.5",
            "-c:a", "aac", "-b:a", "192k",
        ]
    else:
        print(f"[!] no audio at {AUDIO} - video will be silent")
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
