"""
#AdventOfGIS | Door 24: Santa Tracker Route & Waypoints | All 23 stops + landing at Focșani
3D Orthographic globe style inspired by Door 12 (1080x1080, 30 fps, #0a0618 void background,
cyan #00e5ff / magenta #ff2e97 / gold #ffd166, Rudolf red nose pulse, fade to dark).

Traces Santa's route across all 23 waypoints from Doors 1-23 in exact sequence (no nearest-neighbor
reordering), followed by final landing at Focșani, Romania (~45.70° N, 27.18° E), on a rotating
3D orthographic globe with graticule, coastlines, day/night terminator, and twinkling stars.

Usage:
  python 24.py --still        # preview PNG at t = 18.0 s
  python 24.py --still=26.0   # preview PNG near Focșani landing
  python 24.py                # render full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, json, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- config
DOOR_NUM = 24
OUTLINE_FILE = "data/world_outline.geojson"
AUDIO = "Jingle_Bells.mp3"
AUDIO_START = "00:01:38"
OUT = f"door{DOOR_NUM:02d}_santa_tracker_focsani.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
AUTHOR = "Sara AHARON"

T_TITLE = 0.8
T0 = 1.4
FLY_SPAN = 24.5
DUR = 32.0
T_END0, T_END1 = DUR - 2.5, DUR - 0.2

FOCȘANI_NAME = "Focșani, Romania"
FOCȘANI_LON = 27.18
FOCȘANI_LAT = 45.70

BG = "#0a0618"
CYAN = "#00e5ff"
MAGENTA = "#ff2e97"
ORANGE = "#ff7a1a"
GOLD = "#ffd166"
PURPLE = "#3b1f6e"
RUDOLF_RED = "#ff2442"
TXT = "#8a93b0"

CMAP = LinearSegmentedColormap.from_list("santa_globe", [PURPLE, MAGENTA, ORANGE, GOLD])


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- built-in fallback continents
BUILTIN_COASTS = [
    # South America
    [(-81, -5), (-78, 2), (-75, 11), (-62, 10), (-52.8, 5.2), (-50, 1), (-35, -6),
     (-38, -13), (-41, -22), (-48, -28), (-53, -34), (-58, -38), (-65, -42), (-68, -54),
     (-74, -52), (-73, -41), (-71, -30), (-70, -18), (-81, -5)],
    # North & Central America
    [(-78, 9), (-84, 10), (-88, 18), (-97, 20), (-97, 28), (-82, 30), (-80, 25),
     (-81, 31), (-75, 36), (-70, 42), (-64, 45), (-55, 48), (-65, 60), (-80, 63),
     (-95, 70), (-125, 70), (-140, 69), (-165, 65), (-162, 56), (-150, 60), (-136, 57),
     (-124, 48), (-122, 37), (-117, 32), (-110, 24), (-105, 20), (-92, 15), (-78, 9)],
    # Greenland
    [(-44, 60), (-52, 65), (-58, 75), (-40, 82), (-20, 81), (-18, 72), (-32, 66), (-44, 60)],
    # Africa
    [(-17, 15), (-16, 28), (-6, 35), (10, 37), (25, 32), (33, 31), (43, 12), (51, 12),
     (41, -2), (40, -15), (35, -24), (28, -33), (18, -34), (15, -26), (12, -6),
     (9, 4), (2, 6), (-8, 5), (-17, 15)],
    # Europe
    [(-9, 37), (-9, 43), (-2, 48), (2, 51), (8, 54), (10, 58), (5, 61), (16, 69),
     (28, 71), (42, 67), (55, 68), (55, 52), (40, 45), (29, 41), (24, 37), (16, 38),
     (12, 44), (5, 43), (0, 39), (-9, 37)],
    # Asia
    [(29, 41), (40, 42), (52, 38), (55, 52), (55, 68), (75, 72), (105, 77), (140, 73),
     (170, 66), (162, 56), (142, 53), (135, 43), (128, 35), (121, 39), (122, 31),
     (114, 22), (108, 21), (109, 12), (103, 2), (98, 16), (92, 22), (88, 22),
     (80, 8), (72, 21), (67, 25), (56, 26), (50, 30), (48, 13), (36, 28), (35, 36), (29, 41)],
    # Australia
    [(114, -22), (122, -17), (131, -12), (136, -12), (141, -17), (142, -11),
     (149, -20), (153, -28), (150, -37), (144, -38), (137, -35), (131, -32),
     (115, -34), (114, -22)],
    # Antarctica arc
    [(-180, -72), (-120, -74), (-60, -65), (0, -70), (60, -68), (120, -67), (180, -72)],
]


def load_coasts():
    if os.path.exists(OUTLINE_FILE):
        with open(OUTLINE_FILE, encoding="utf-8") as f:
            g = json.load(f)
        rings = []

        def geom(gm):
            if gm["type"] == "Polygon":
                rings.extend(gm["coordinates"])
            elif gm["type"] == "MultiPolygon":
                for p in gm["coordinates"]:
                    rings.extend(p)
            elif gm["type"] == "GeometryCollection":
                for x in gm["geometries"]:
                    geom(x)

        feats = g["features"] if g.get("type") == "FeatureCollection" else [g]
        for ft in feats:
            geom(ft["geometry"] if ft.get("type") == "Feature" else ft)
        return [np.array(r)[:, :2] for r in rings if len(r) > 2]
    return [np.array(c, dtype=float) for c in BUILTIN_COASTS]


# ---------------------------------------------------------------- waypoints & 3D route
def build_santa_waypoints():
    """
    Exact sequence of Doors 1..23 from the AdventOfGIS schedule, followed by Stop 24: Focșani.
    """
    stops_23 = [
        (1,  "Danube Delta",              29.65,  45.15),
        (2,  "Vienna",                    16.37,  48.21),
        (3,  "Prague",                    14.42,  50.08),
        (4,  "Venice",                    12.32,  45.44),
        (5,  "Istanbul (Bosphorus)",      29.05,  41.12),
        (6,  "Norwegian mountains",        8.45,  61.60),
        (7,  "Brittany (Ys)",             -3.85,  48.35),
        (8,  "São Paulo",                -46.63, -23.55),
        (9,  "Indian Ocean gravity hole", 79.50,   4.50),
        (10, "Nile Delta",                31.10,  31.10),
        (11, "Black Summer, Australia",  150.20, -34.50),
        (12, "Kourou spaceport",          -52.77,   5.24),
        (13, "Commonwealth Bay, Ant.",   142.66, -67.00),
        (14, "Buenos Aires",             -58.38, -34.60),
        (15, "Banks Peninsula, NZ",      172.90, -43.73),
        (16, "Giant's Causeway",          -6.52,  55.24),
        (17, "Ganges-Brahmaputra",        89.80,  23.40),
        (18, "Baikonur steppe",           63.30,  45.96),
        (19, "Denali, Alaska",          -151.01,  63.07),
        (20, "Kyoto cherry blossoms",    135.77,  35.01),
        (21, "Mauna Loa CO2, Hawaii",   -155.58,  19.54),
        (22, "San Francisco, 1906",     -122.42,  37.77),
        (23, "Magnetic North Pole",      139.20,  85.80),
    ]
    return stops_23 + [(24, FOCȘANI_NAME, FOCȘANI_LON, FOCȘANI_LAT)]


def build_santa_trajectory(waypoints, sub_pts=45):
    """
    Builds a smooth flight path connecting waypoints strictly in list order (1 -> 24),
    with a subtle altitude lift above the globe along each leg.
    """
    coords = np.array([[w[2], w[3]] for w in waypoints], dtype=float)
    n_legs = len(coords) - 1

    all_lon, all_lat, all_alt, all_prog = [], [], [], []
    for i in range(n_legs):
        lon_a, lat_a = coords[i]
        lon_b, lat_b = coords[i + 1]
        dlon = ((lon_b - lon_a + 180.0) % 360.0) - 180.0
        dlat = lat_b - lat_a
        span = np.hypot(dlon, dlat)

        u = np.linspace(0.0, 1.0, sub_pts, endpoint=(i == n_legs - 1))
        lons = ((lon_a + dlon * u + 180.0) % 360.0) - 180.0
        lats = np.clip(lat_a + dlat * u + min(10.0, 0.065 * span) * np.sin(np.pi * u), -84.0, 88.0)
        # Altitude above globe surface (1.0 = surface, 1.12 = peak sleigh arc)
        alt_r = 1.0 + min(0.11, 0.0007 * span) * np.sin(np.pi * u)
        prog = (i + u) / n_legs

        all_lon.append(lons)
        all_lat.append(lats)
        all_alt.append(alt_r)
        all_prog.append(prog)

    return (
        coords,
        np.concatenate(all_lon),
        np.concatenate(all_lat),
        np.concatenate(all_alt),
        np.concatenate(all_prog),
    )


def ortho_project(lon_deg, lat_deg, lon0_deg, lat0_deg, r=1.0):
    lam = np.radians(lon_deg)
    phi = np.radians(lat_deg)
    lam0 = np.radians(lon0_deg)
    phi0 = np.radians(lat0_deg)

    dlam = lam - lam0
    cos_c = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(dlam)
    x = r * np.cos(phi) * np.sin(dlam)
    y = r * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(dlam))
    return x, y, cos_c


def clip_front_segments(x, y, vis_mask):
    segs = []
    idx = np.where(vis_mask)[0]
    if len(idx) == 0:
        return segs
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for part in np.split(idx, splits):
        if len(part) >= 2:
            segs.append((x[part], y[part]))
    return segs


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
    waypoints = build_santa_waypoints()
    wp_coords, path_lon, path_lat, path_alt, path_prog = build_santa_trajectory(waypoints, sub_pts=45)
    coasts = load_coasts()

    n_stops = len(waypoints)
    n_path = len(path_lon)

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.17, 0.94, 0.65])
    ax.set_facecolor(BG)
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.42, 1.42)
    ax.set_aspect("equal")
    ax.axis("off")

    # Background stars
    rng = np.random.default_rng(2424)
    n_stars = 160
    sx = rng.uniform(-1.42, 1.42, n_stars)
    sy = rng.uniform(-1.42, 1.42, n_stars)
    keep = np.hypot(sx, sy) > 1.03
    sx, sy = sx[keep], sy[keep]
    s_sizes = rng.uniform(1.5, 11.0, len(sx))
    s_phase = rng.uniform(0, 2 * np.pi, len(sx))
    s_cols = rng.choice(["#ffffff", CYAN, MAGENTA, GOLD], size=len(sx), p=[0.65, 0.18, 0.09, 0.08])
    stars_sc = ax.scatter(sx, sy, s=s_sizes, c=s_cols, edgecolors="none", zorder=0)

    # Globe sphere & glowing cyan limb
    th = np.linspace(0, 2 * np.pi, 360)
    globe_fill = plt.Circle((0, 0), 1.0, facecolor="#110b29", edgecolor="none", zorder=1)
    ax.add_patch(globe_fill)
    for rad, lw, al in [(1.045, 7.0, 0.06), (1.022, 3.5, 0.14), (1.005, 1.5, 0.55)]:
        ax.plot(rad * np.cos(th), rad * np.sin(th), color=CYAN, lw=lw, alpha=al, zorder=2)

    # Day/Night terminator shading
    term_patch = plt.Polygon(np.zeros((3, 2)), closed=True, facecolor="#05030e",
                             edgecolor="none", alpha=0.50, zorder=3)
    ax.add_patch(term_patch)

    # Dynamic graticule & coastline pools
    grat_lines = [ax.plot([], [], color=CYAN, lw=0.65, alpha=0.22, zorder=4)[0] for _ in range(44)]
    coast_lines = [ax.plot([], [], color="#6e7bb8", lw=0.95, alpha=0.72, zorder=5)[0] for _ in range(180)]

    # Ground trail & elevated sleigh flight arc
    ground_trail = ax.plot([], [], color=MAGENTA, lw=1.4, alpha=0.55, ls="--", zorder=6)[0]
    route_glow = ax.plot([], [], color=GOLD, lw=5.5, alpha=0.24, zorder=7)[0]
    route_trail = ax.plot([], [], color=GOLD, lw=2.2, alpha=0.95, zorder=8)[0]

    # Waypoints on globe surface
    wp_sc = ax.scatter([], [], s=34, c=CYAN, edgecolors="white", linewidths=0.7, zorder=8)
    focsani_ring = ax.scatter([], [], s=150, facecolors="none", edgecolors=GOLD, lw=1.4, zorder=9)
    focsani_lbl = ax.annotate("Focșani", (0, 0), xytext=(8, 6), textcoords="offset points",
                              color=GOLD, size=9.5, weight="bold", zorder=12)

    # Compact sleigh + pulsing Rudolf red nose
    sleigh_dot = ax.scatter([], [], s=56, c="white", edgecolors=GOLD, linewidths=1.4, zorder=10)
    rudolf_pulse_outer = ax.plot([], [], color=RUDOLF_RED, lw=2.2, alpha=0.0, zorder=11)[0]
    rudolf_pulse_glow = ax.plot([], [], color=RUDOLF_RED, lw=7.5, alpha=0.0, zorder=10)[0]
    rudolf_nose = ax.scatter([], [], s=32, c=RUDOLF_RED, edgecolors="#ffffff", linewidths=0.7, alpha=0.0, zorder=12)

    sleigh_lbl = ax.annotate("", (0, 0), xytext=(10, 10), textcoords="offset points",
                             color="#ffffff", size=9.5, weight="bold", alpha=0.0, zorder=12)

    # Header & Footer
    title = fig.text(0.06, 0.93, "Santa Tracker Route", color="white",
                     size=25, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Happy Holidays",
                   color=MAGENTA, size=14, alpha=0)
    status_txt = fig.text(0.06, 0.855, "", color=CYAN, size=12.5, alpha=0)

    counter = fig.text(0.94, 0.93, "", color=CYAN, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")

    fig.text(0.06, 0.075, "Bars = leg progress (purple → gold)  ·  red pulse = Rudolf nose  ·  white dot = sleigh",
             color=TXT, size=9, va="center")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door {DOOR_NUM}: Santa Tracker Route & Waypoints | {AUTHOR}",
             color=TXT, size=8)
    fig.text(0.06, 0.022, f"Route: Doors 1–23 Waypoints + Focșani (45.70°N, 27.18°E)  |  Music: James Lord Pierpont, Jingle Bells",
             color=TXT, size=8)

    # Bottom Timeline (24 stops)
    tl = fig.add_axes([0.06, 0.105, 0.88, 0.05])
    tl.axis("off")
    n_bars = n_stops
    b_heights = np.linspace(0.35, 1.0, n_bars)
    bars = tl.bar(np.arange(n_bars), b_heights, width=0.72,
                  color=[CMAP(i / max(n_bars - 1, 1)) for i in range(n_bars)])
    tl.set_xlim(-1, n_bars)
    tl.set_ylim(-0.5, 1.4)

    for pos, lbl in [(0, "Stop 1"), (23, "Home")]:
        ha = "right" if pos == 23 else ("left" if pos == 0 else "center")
        tl.text(pos, -0.14, lbl, color=TXT, size=7, ha=ha, va="top")

    head_line = tl.axvline(0, color="white", lw=1.0, alpha=0)
    head_dot = tl.scatter([0], [1.12], s=34, c="white", alpha=0, zorder=5)
    focsani_star = tl.scatter([n_bars - 1], [1.22], marker="*", s=110, c=GOLD, alpha=0, zorder=6)

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    grat_geo = []
    for lo in range(-180, 180, 15):
        la = np.linspace(-88, 88, 120)
        grat_geo.append((np.full_like(la, lo, dtype=float), la))
    for la in range(-75, 90, 15):
        lo = np.linspace(-180, 180, 180)
        grat_geo.append((lo, np.full_like(lo, la, dtype=float)))

    def frame(t):
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.4 * t + s_phase))
        stars_sc.set_alpha(tw)

        prog = float(np.clip((t - T0) / FLY_SPAN, 0, 1))
        idx = int(prog * (n_path - 1))
        cur_p = float(path_prog[idx])

        cur_stop_idx = min(n_stops - 1, max(0, int(np.floor(cur_p * (n_stops - 1)))))
        _, cur_stop_name, cur_lon, cur_lat = waypoints[cur_stop_idx]

        # Smooth globe rotation following Santa's current position, settling toward Focșani at landing
        land_blend = ss(0.85, 1.0, prog)
        target_lon = path_lon[idx] * (1.0 - land_blend) + FOCȘANI_LON * land_blend
        target_lat = path_lat[idx] * 0.55 * (1.0 - land_blend) + FOCȘANI_LAT * land_blend

        follow = ss(T0, T0 + 2.5, t)
        cam_lon = wp_coords[0, 0] * (1.0 - follow) + target_lon * follow
        cam_lat = wp_coords[0, 1] * 0.55 * (1.0 - follow) + target_lat * follow

        # Graticule
        gi = 0
        for glo, gla in grat_geo:
            gx, gy, gc = ortho_project(glo, gla, cam_lon, cam_lat, 1.0)
            for sx_seg, sy_seg in clip_front_segments(gx, gy, gc > 0):
                if gi < len(grat_lines):
                    grat_lines[gi].set_data(sx_seg, sy_seg)
                    gi += 1
        for k_rem in range(gi, len(grat_lines)):
            grat_lines[k_rem].set_data([], [])

        # Coastlines
        ci = 0
        for ring in coasts:
            cx, cy, cc = ortho_project(ring[:, 0], ring[:, 1], cam_lon, cam_lat, 1.0)
            for sx_seg, sy_seg in clip_front_segments(cx, cy, cc > 0):
                if ci < len(coast_lines):
                    coast_lines[ci].set_data(sx_seg, sy_seg)
                    ci += 1
        for k_rem in range(ci, len(coast_lines)):
            coast_lines[k_rem].set_data([], [])

        # Day/night terminator
        sun_lon = cam_lon - 52.0 - 15.0 * prog
        ang = np.linspace(-np.pi / 2, np.pi / 2, 100)
        tx = np.cos(ang) * np.cos(np.radians(sun_lon - cam_lon))
        ty = np.sin(ang)
        limb = np.linspace(np.pi / 2, 3 * np.pi / 2, 100)
        term_patch.set_xy(np.column_stack([np.concatenate([tx, np.cos(limb)]),
                                          np.concatenate([ty, np.sin(limb)])]))

        # Focșani beacon
        fx, fy, fc = ortho_project(FOCȘANI_LON, FOCȘANI_LAT, cam_lon, cam_lat, 1.0)
        f_vis = float(fc > 0) * ss(0.4, 1.2, t)
        focsani_ring.set_offsets([[fx, fy]])
        focsani_ring.set_alpha(0.85 * f_vis)
        focsani_ring.set_sizes([140 + 70 * np.sin(4.0 * t)])
        focsani_lbl.xy = (fx, fy)
        focsani_lbl.set_alpha(f_vis)

        # Waypoints on front hemisphere
        wx, wy, wc = ortho_project(wp_coords[:, 0], wp_coords[:, 1], cam_lon, cam_lat, 1.0)
        front_mask = wc > 0
        if np.any(front_mask):
            wp_sc.set_offsets(np.column_stack([wx[front_mask], wy[front_mask]]))
            stop_fracs = np.linspace(0.0, 1.0, n_stops)
            reached = (stop_fracs[front_mask] <= cur_p + 1e-6)
            sizes = np.where(reached, 44.0, 22.0)
            sizes[-1] = 68.0 if front_mask[-1] else sizes[-1]
            wp_sc.set_sizes(sizes)
            wp_sc.set_alpha(0.90 * ss(T0 - 0.3, T0 + 0.4, t))
        else:
            wp_sc.set_offsets(np.empty((0, 2)))

        # Ground track & elevated flight arc
        sl = slice(0, idx + 1)
        gx_tr, gy_tr, gc_tr = ortho_project(path_lon[sl], path_lat[sl], cam_lon, cam_lat, 1.0)
        g_segs = clip_front_segments(gx_tr, gy_tr, gc_tr > 0)
        if g_segs:
            ground_trail.set_data(g_segs[-1][0], g_segs[-1][1])
        else:
            ground_trail.set_data([], [])

        ox, oy, oc = ortho_project(path_lon[sl], path_lat[sl], cam_lon, cam_lat, path_alt[sl])
        limb_lim = -np.sqrt(np.maximum(0.0, 1.0 - 1.0 / (path_alt[sl] ** 2)))
        o_segs = clip_front_segments(ox, oy, oc > limb_lim)
        if o_segs:
            route_glow.set_data(o_segs[-1][0], o_segs[-1][1])
            route_trail.set_data(o_segs[-1][0], o_segs[-1][1])
        else:
            route_glow.set_data([], [])
            route_trail.set_data([], [])

        # Current sleigh & pulsing Rudolf red nose
        sleigh_a = ss(T0 - 0.2, T0 + 0.4, t)
        sx_now, sy_now, sc_now = ortho_project(path_lon[idx], path_lat[idx], cam_lon, cam_lat, path_alt[idx])
        s_vis = float(sc_now > -np.sqrt(max(0.0, 1.0 - 1.0 / (path_alt[idx] ** 2)))) * sleigh_a

        rudolf_beat = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * t)
        nose_dx = 0.032
        nose_dy = 0.018 * np.sin(2.0 * np.pi * 1.5 * t)
        nx_now = sx_now + nose_dx
        ny_now = sy_now + nose_dy

        sleigh_dot.set_offsets([[sx_now, sy_now]])
        sleigh_dot.set_alpha(s_vis)

        rudolf_nose.set_offsets([[nx_now, ny_now]])
        rudolf_nose.set_alpha(s_vis)
        rudolf_nose.set_sizes([28.0 + 18.0 * rudolf_beat])

        pulse_rad = 0.022 + 0.048 * rudolf_beat
        rudolf_pulse_outer.set_data(nx_now + pulse_rad * np.cos(th), ny_now + pulse_rad * np.sin(th))
        rudolf_pulse_outer.set_alpha(s_vis * (0.45 + 0.55 * rudolf_beat))
        rudolf_pulse_glow.set_data(nx_now + pulse_rad * np.cos(th), ny_now + pulse_rad * np.sin(th))
        rudolf_pulse_glow.set_alpha(s_vis * 0.25 * (0.5 + 0.5 * rudolf_beat))

        sleigh_lbl.xy = (sx_now, sy_now)
        sleigh_lbl.set_text(f"#{cur_stop_idx + 1} · {cur_stop_name}")
        sleigh_lbl.set_alpha(s_vis)

        # Counter & status line
        n_reached = int(np.sum(np.linspace(0.0, 1.0, n_stops) <= cur_p + 1e-6))
        if prog >= 0.999:
            counter.set_text("LANDED · FOCȘANI")
            status_txt.set_text("Santa landed in Focșani, Romania (45.70°N, 27.18°E) · Happy Holidays!")
        else:
            counter.set_text(f"STOP {n_reached:02d} / {n_stops}")
            status_txt.set_text(
                f"LEG {n_reached:02d}/{n_stops}  ·  {cur_stop_name}  ·  "
                f"LAT {path_lat[idx]:+5.1f}°  LON {path_lon[idx]:+6.1f}°"
            )
        counter.set_alpha(ss(T0 - 0.3, T0 + 0.3, t))
        status_txt.set_alpha(ss(T0 - 0.2, T0 + 0.4, t))

        # Timeline update
        k_bar = min(int(prog * (n_bars - 1)), n_bars - 1)
        for i, b in enumerate(bars):
            b.set_alpha(0.95 if i <= k_bar else 0.22)
        px = prog * (n_bars - 1)
        pa = ss(T0 - 0.2, T0 + 0.3, t)
        head_line.set_xdata([px, px])
        head_line.set_alpha(0.75 * pa)
        head_dot.set_offsets([[px, 1.12]])
        head_dot.set_alpha(pa)
        focsani_star.set_alpha(0.5 + 0.5 * pa)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a_ for a_ in sys.argv if a_.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else 18.0
        frame(t)
        fig.savefig("door24_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door24_still.png (t={t}s)")
        return

    audio_file = resolve_audio_path(AUDIO)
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
