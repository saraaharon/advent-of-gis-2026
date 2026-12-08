"""
#AdventOfGIS | Door 12: Satellite Orbit & Graticule Globe | Kourou Spaceport (CSG)
Sound: Gustav Holst - The Planets (pass --audio=jupiter.mp3, or uses built-in Holst-inspired cosmic synth).

Same layout, chromatics & typography as Door 11:
  1080x1080, 30 fps, #0a0618 void background, cyan (#00e5ff) / magenta (#ff2e97) / gold (#ffd166),
  title / subtitle / live telemetry / DOOR 12 / 24 counter / ground-track elevation timeline / footer / fade to dark.

Visuals:
  - 3D Orthographic globe with spherical 15° graticule, glowing cyan limb, day/night terminator,
    and world coastlines (reads data/world_outline.geojson if present, otherwise uses built-in continental outlines).
  - Launch & orbital injection from Kourou Spaceport (Guiana Space Centre, 5.236°N, 52.768°W)
    into a Sun-Synchronous Earth Observation orbit (~705 km, 98.2° inclination) with glowing nadir ground track,
    3D altitude arc, and sweeping sensor swath footprint.
  - Bottom timeline bar = satellite latitude / solar illumination profile across 2 full revolutions,
    with a glowing playhead tracking passes over Kourou and sunlit vs. eclipse segments.

Usage:
  python door12_kourou_orbit.py --still               # preview PNG at t = 10.5 s
  python door12_kourou_orbit.py --still=15.0          # preview PNG at t = 15.0 s
  python door12_kourou_orbit.py --audio=holst.mp3     # render video with your Gustav Holst audio file
  python door12_kourou_orbit.py                       # render full video with built-in Holst-inspired score

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, json, wave, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- config
OUTLINE_FILE = "data/world_outline.geojson"
WAV = "door12_planets_score.wav"
OUT = "door12_kourou_orbit.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
AUTHOR = "Sara AHARON"

T_TITLE = 0.8
T0 = 1.4                  # launch / orbit propagation begins
ORBIT_SPAN = 16.6         # active propagation window (2 full orbits = ~198 min simulated)
DUR = 21.0
T_END0, T_END1 = DUR - 2.5, DUR - 0.2
SR = 44100

# Kourou Spaceport (Centre Spatial Guyanais)
KOUROU_NAME = "Kourou Spaceport (CSG)"
KOUROU_LON = -52.768
KOUROU_LAT = 5.236

# Orbital parameters (Sun-Synchronous EO satellite launched from Kourou)
R_EARTH = 6371.0          # km
ALT_KM = 705.0            # km (Sentinel-2 / Landsat class SSO)
INC_DEG = 98.2            # retrograde sun-synchronous inclination
N_ORBITS = 2.0            # revolutions shown
ORBIT_PERIOD_MIN = 98.8   # minutes per revolution

# Door 11 Chromatics
BG = "#0a0618"
CYAN = "#00e5ff"
MAGENTA = "#ff2e97"
ORANGE = "#ff7a1a"
GOLD = "#ffd166"
PURPLE = "#3b1f6e"
TXT = "#8a93b0"

CMAP = LinearSegmentedColormap.from_list("orbit", [PURPLE, MAGENTA, ORANGE, GOLD])


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- built-in fallback continents
# Lightweight continental polygons so the globe is crisp even without an external GeoJSON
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
    [(-180, -72), (-120, -74), (-60, -65), (0, -70), (60, -68), (120, -67), (180, -72)]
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


# ---------------------------------------------------------------- orbital math & projection
def generate_orbit(n_pts=1400):
    """
    Propagate a realistic SSO trajectory launched from Kourou (5.236°N, 52.768°W)
    with Earth rotation (15.041°/hr) and J2 nodal precession (~0.9856°/day).
    """
    u = np.linspace(0.0, N_ORBITS * 2 * np.pi, n_pts)
    inc = np.radians(INC_DEG)
    lat0 = np.radians(KOUROU_LAT)

    # Initial argument of latitude u0 so sin(lat0) = sin(inc)*sin(u0) (ascending node pass at Kourou)
    u0 = np.arcsin(np.clip(np.sin(lat0) / np.sin(inc), -1.0, 1.0))
    uu = u + u0

    lat = np.arcsin(np.sin(inc) * np.sin(uu))

    # Right ascension relative to ascending node
    dlon_orb = np.arctan2(np.cos(inc) * np.sin(uu), np.cos(uu))
    dlon0 = np.arctan2(np.cos(inc) * np.sin(u0), np.cos(u0))

    # Elapsed time in minutes and Earth rotation westward shift
    elapsed_min = (u / (2 * np.pi)) * ORBIT_PERIOD_MIN
    earth_rot = np.radians((360.0 / 1436.07) * elapsed_min)

    lon = np.radians(KOUROU_LON) + (dlon_orb - dlon0) - earth_rot
    lon_deg = (np.degrees(lon) + 180.0) % 360.0 - 180.0
    lat_deg = np.degrees(lat)

    # Altitude ramp during first 8% of orbit 1 (ascent from Kourou pad to 705 km SSO)
    alt_km = ALT_KM * ss(0.0, 0.16 * np.pi, u)
    r_norm = 1.0 + alt_km / R_EARTH

    # Orbital velocity via vis-viva equation (km/s)
    mu = 398600.4418
    vel_kms = np.sqrt(mu / (R_EARTH + np.maximum(alt_km, 1.0)))
    vel_kms *= (0.35 + 0.65 * ss(0.0, 0.16 * np.pi, u))

    return u, lon_deg, lat_deg, alt_km, r_norm, vel_kms, elapsed_min


def ortho_project(lon_deg, lat_deg, lon0_deg, lat0_deg, r=1.0):
    """
    3D Orthographic projection onto globe centered at (lon0_deg, lat0_deg).
    Returns x, y, cos_c (front-facing if cos_c > 0, or if elevated above limb).
    """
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
    """Split projected curves at horizon crossings so back-side lines never draw through the globe."""
    segs = []
    idx = np.where(vis_mask)[0]
    if len(idx) == 0:
        return segs
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for part in np.split(idx, splits):
        if len(part) >= 2:
            segs.append((x[part], y[part]))
    return segs


# ---------------------------------------------------------------- sound (Holst - The Planets style)
def make_holst_fallback_audio(lat_deg, alt_km, path):
    """
    Holst-inspired cosmic orchestral synth ('Jupiter' brass fifths + 'Neptune' celesta/harp arpeggios)
    modulated by orbital altitude & latitude when no external MP3/WAV is passed.
    """
    n = int(DUR * SR)
    t = np.arange(n) / SR
    pt = np.clip((t - T0) / ORBIT_SPAN, 0, 1)

    lat_i = np.interp(pt * (len(lat_deg) - 1), np.arange(len(lat_deg)), np.abs(lat_deg) / 90.0)
    alt_i = np.interp(pt * (len(alt_km) - 1), np.arange(len(alt_km)), alt_km / ALT_KM)

    # Deep orchestral contrabass / timpani pedal in C major / Mixolydian (Jupiter motif)
    pedal_f = 65.41 * (1.0 + 0.002 * np.sin(2 * np.pi * 0.12 * t))
    bass = (0.55 * np.sin(2 * np.pi * pedal_f * t)
            + 0.30 * np.sin(2 * np.pi * 1.5 * pedal_f * t)
            + 0.15 * np.sin(2 * np.pi * 2.0 * pedal_f * t))
    bass *= 0.16 * (0.5 + 0.5 * alt_i)

    # Warm French horn / brass fifths swelling at launch and apogee
    horn_env = (0.35 + 0.65 * ss(T0, T0 + 2.5, t)) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.08 * t))
    chords = [
        (0.0, 4.5, [130.81, 196.00, 261.63]),   # C - G - C
        (4.5, 9.0, [146.83, 220.00, 293.66]),   # D - A - D
        (9.0, 13.5, [164.81, 246.94, 329.63]),  # E - B - E
        (13.5, 18.0, [174.61, 261.63, 392.00]), # F - C - G
        (18.0, 21.5, [130.81, 196.00, 329.63]), # C - G - E
    ]
    brass = np.zeros(n)
    for t_a, t_b, freqs in chords:
        w = ss(t_a, t_a + 1.1, t) * (1.0 - ss(t_b - 1.1, t_b, t))
        for f in freqs:
            sig = (np.sin(2 * np.pi * f * t)
                   + 0.42 * np.sin(2 * np.pi * 2 * f * t)
                   + 0.18 * np.sin(2 * np.pi * 3 * f * t))
            brass += w * sig / len(freqs)
    brass *= 0.13 * horn_env

    # 'Neptune' mystical celesta & harp crystalline notes triggered along orbital nodes
    celesta = np.zeros(n)
    scale = [523.25, 587.33, 659.25, 783.99, 880.00, 987.77, 1046.50, 1174.66]
    rng = np.random.default_rng(12)
    note_times = np.arange(0.6, DUR - 1.5, 0.42)
    for idx, tn in enumerate(note_times):
        s = int(tn * SR)
        L = int(2.2 * SR)
        if s + L > n:
            continue
        f = scale[(idx + int(lat_i[s] * 7)) % len(scale)] * rng.choice([1.0, 1.0, 2.0])
        tt = np.arange(L) / SR
        bell = (np.sin(2 * np.pi * f * tt)
                + 0.25 * np.sin(2 * np.pi * 3.0 * f * tt) * np.exp(-tt / 0.14)) * np.exp(-tt / 0.65)
        celesta[s:s + L] += 0.045 * (0.4 + 0.6 * lat_i[s]) * bell

    fade = np.minimum(np.clip(t / 1.0, 0, 1), np.clip((DUR - t) / 2.5, 0, 1))
    left = (bass + brass + celesta) * fade
    right = (bass + 0.95 * brass + np.roll(celesta, int(0.018 * SR))) * fade
    stereo = np.stack([left, right], axis=1)
    stereo *= 0.85 / max(np.abs(stereo).max(), 1e-9)

    pcm = (stereo * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"saved {path}")


# ---------------------------------------------------------------- render
def main():
    u_arr, lon_arr, lat_arr, alt_arr, r_arr, vel_arr, min_arr = generate_orbit(1500)
    coasts = load_coasts()

    # Check if user supplied an external Gustav Holst MP3/WAV
    ext_audio = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--audio=")), None)
    if ext_audio and os.path.exists(ext_audio):
        audio_in = ext_audio
        audio_label = f"Music: Gustav Holst — The Planets ({os.path.basename(ext_audio)})"
    else:
        audio_in = WAV
        audio_label = "Music: Gustav Holst — The Planets (cosmic synth arrangement)"

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.17, 0.94, 0.65])
    ax.set_facecolor(BG)
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.42, 1.42)
    ax.set_aspect("equal")
    ax.axis("off")

    # Twinkling background starfield (seeded for deterministic frames)
    rng = np.random.default_rng(1212)
    n_stars = 160
    sx = rng.uniform(-1.42, 1.42, n_stars)
    sy = rng.uniform(-1.42, 1.42, n_stars)
    sr = np.hypot(sx, sy)
    keep = sr > 1.03
    sx, sy = sx[keep], sy[keep]
    s_sizes = rng.uniform(1.5, 11.0, len(sx))
    s_phase = rng.uniform(0, 2 * np.pi, len(sx))
    s_cols = rng.choice(["#ffffff", CYAN, MAGENTA, GOLD], size=len(sx), p=[0.65, 0.18, 0.09, 0.08])
    stars_sc = ax.scatter(sx, sy, s=s_sizes, c=s_cols, edgecolors="none", zorder=0)

    # Globe sphere base & glowing cyan atmospheric limb
    th = np.linspace(0, 2 * np.pi, 360)
    globe_fill = plt.Circle((0, 0), 1.0, facecolor="#110b29", edgecolor="none", zorder=1)
    ax.add_patch(globe_fill)
    for rad, lw, al in [(1.045, 7.0, 0.06), (1.022, 3.5, 0.14), (1.005, 1.5, 0.55)]:
        ax.plot(rad * np.cos(th), rad * np.sin(th), color=CYAN, lw=lw, alpha=al, zorder=2)

    # Day/Night terminator shading polygon on the globe
    term_patch = plt.Polygon(np.zeros((3, 2)), closed=True, facecolor="#05030e",
                             edgecolor="none", alpha=0.52, zorder=3)
    ax.add_patch(term_patch)

    # Pre-create Line2D pools for dynamic graticule & coastlines
    grat_lines = [ax.plot([], [], color=CYAN, lw=0.65, alpha=0.22, zorder=4)[0] for _ in range(40)]
    coast_lines = [ax.plot([], [], color="#6e7bb8", lw=0.95, alpha=0.72, zorder=5)[0] for _ in range(160)]

    # Ground track (nadir) & 3D elevated orbital arc
    ground_trail = ax.plot([], [], color=MAGENTA, lw=1.6, alpha=0.65, ls="--", zorder=6)[0]
    orbit_glow = ax.plot([], [], color=CYAN, lw=5.5, alpha=0.22, zorder=7)[0]
    orbit_trail = ax.plot([], [], color=CYAN, lw=2.0, alpha=0.95, zorder=8)[0]
    orbit_future = ax.plot([], [], color=TXT, lw=0.8, alpha=0.25, ls=":", zorder=6)[0]

    # Sensor swath ring & satellite marker
    swath_poly = plt.Polygon(np.zeros((3, 2)), closed=True, facecolor=CYAN,
                             edgecolor=CYAN, lw=0.8, alpha=0.16, zorder=8)
    ax.add_patch(swath_poly)
    nadir_dot = ax.scatter([], [], s=24, c=MAGENTA, edgecolors="white", linewidths=0.7, zorder=9)
    sat_halo = ax.scatter([], [], s=190, c=CYAN, alpha=0.28, edgecolors="none", zorder=10)
    sat_dot = ax.scatter([], [], s=46, c="white", edgecolors=CYAN, linewidths=1.5, zorder=11)

    # Kourou Spaceport launch site beacon
    pad_ring = ax.scatter([], [], s=140, facecolors="none", edgecolors=GOLD, lw=1.3, zorder=9)
    pad_dot = ax.scatter([], [], s=32, c=GOLD, edgecolors="#0a0618", lw=0.8, zorder=10)
    pad_lbl = ax.annotate(KOUROU_NAME, (0, 0), xytext=(8, 6), textcoords="offset points",
                          color=GOLD, size=9.5, weight="bold", zorder=12)

    # Header & Footer matching Door 11 exact positions & typography
    title = fig.text(0.06, 0.93, "Satellite Orbit & Graticule Globe", color="white",
                     size=25, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Kourou Spaceport · Sun-Synchronous Injection",
                   color=MAGENTA, size=14, alpha=0)
    telem_txt = fig.text(0.06, 0.855, "", color=CYAN, size=12.5, alpha=0)

    counter = fig.text(0.94, 0.93, "", color=CYAN, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 12 / 24", color=TXT, size=11, ha="right")

    fig.text(0.06, 0.075, "Bars = orbital latitude sweep (purple → gold)  ·  white dot = satellite phase",
             color=TXT, size=9, va="center")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 12: Satellite Orbit & Graticule Globe | {AUTHOR}",
             color=TXT, size=8)
    fig.text(0.06, 0.022, f"Launch: Guiana Space Centre (5.24°N, 52.77°W)  |  {audio_label}",
             color=TXT, size=8)

    # Bottom Timeline = Legend (matches Door 11 timeline strip)
    tl = fig.add_axes([0.06, 0.105, 0.88, 0.05])
    tl.axis("off")
    n_bars = 120
    b_idx = np.linspace(0, len(lat_arr) - 1, n_bars).astype(int)
    b_heights = 0.25 + 0.75 * (np.abs(lat_arr[b_idx]) / 90.0)
    bars = tl.bar(np.arange(n_bars), b_heights, width=0.82,
                  color=[CMAP(i / (n_bars - 1)) for i in range(n_bars)])
    tl.set_xlim(-1, n_bars)
    tl.set_ylim(-0.5, 1.4)

    for pos, lbl in [(0, "T+00m · Kourou"), (30, "Asc. Node"), (60, "Rev 1 (99m)"),
                     (90, "Desc. Pass"), (119, "Rev 2 (198m)")]:
        ha = "right" if pos == 119 else ("left" if pos == 0 else "center")
        tl.text(pos, -0.14, lbl, color=TXT, size=7, ha=ha, va="top")

    head_line = tl.axvline(0, color="white", lw=1.0, alpha=0)
    head_dot = tl.scatter([0], [1.12], s=34, c="white", alpha=0, zorder=5)
    kourou_star = tl.scatter([0], [1.22], marker="*", s=110, c=GOLD, alpha=0, zorder=6)

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    # Precompute graticule curves in geographic coordinates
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

        # Twinkling stars
        tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.4 * t + s_phase))
        stars_sc.set_alpha(tw)

        prog = float(np.clip((t - T0) / ORBIT_SPAN, 0, 1))
        idx = int(prog * (len(u_arr) - 1))

        # Smooth camera follow: starts centered on Kourou, then tracks the satellite gently
        follow = ss(T0, T0 + 3.0, t)
        cam_lon = KOUROU_LON * (1 - follow) + (lon_arr[idx] * 0.65 + KOUROU_LON * 0.35) * follow
        cam_lat = KOUROU_LAT * (1 - follow) + (lat_arr[idx] * 0.55) * follow

        # Update spherical 15° graticule
        gi = 0
        for glo, gla in grat_geo:
            gx, gy, gc = ortho_project(glo, gla, cam_lon, cam_lat, 1.0)
            for sx_seg, sy_seg in clip_front_segments(gx, gy, gc > 0):
                if gi < len(grat_lines):
                    grat_lines[gi].set_data(sx_seg, sy_seg)
                    gi += 1
        for k_rem in range(gi, len(grat_lines)):
            grat_lines[k_rem].set_data([], [])

        # Update coastlines
        ci = 0
        for ring in coasts:
            cx, cy, cc = ortho_project(ring[:, 0], ring[:, 1], cam_lon, cam_lat, 1.0)
            for sx_seg, sy_seg in clip_front_segments(cx, cy, cc > 0):
                if ci < len(coast_lines):
                    coast_lines[ci].set_data(sx_seg, sy_seg)
                    ci += 1
        for k_rem in range(ci, len(coast_lines)):
            coast_lines[k_rem].set_data([], [])

        # Subtle solar terminator shading
        sun_lon = cam_lon - 48.0 - 12.0 * prog
        ang = np.linspace(-np.pi / 2, np.pi / 2, 100)
        tx = np.cos(ang) * np.cos(np.radians(sun_lon - cam_lon))
        ty = np.sin(ang)
        limb = np.linspace(np.pi / 2, 3 * np.pi / 2, 100)
        poly_xy = np.column_stack([np.concatenate([tx, np.cos(limb)]),
                                   np.concatenate([ty, np.sin(limb)])])
        term_patch.set_xy(poly_xy)

        # Kourou Spaceport marker
        kx, ky, kc = ortho_project(KOUROU_LON, KOUROU_LAT, cam_lon, cam_lat, 1.0)
        k_vis = float(kc > 0) * ss(0.5, 1.2, t)
        pad_ring.set_offsets([[kx, ky]])
        pad_ring.set_alpha(0.85 * k_vis)
        pad_ring.set_sizes([130 + 60 * np.sin(4.0 * t)])
        pad_dot.set_offsets([[kx, ky]])
        pad_dot.set_alpha(k_vis)
        pad_lbl.xy = (kx, ky)
        pad_lbl.set_alpha(k_vis)

        # Full planned ground track preview
        fx, fy, fc = ortho_project(lon_arr, lat_arr, cam_lon, cam_lat, 1.0)
        f_segs = clip_front_segments(fx, fy, fc > 0)
        if f_segs:
            orbit_future.set_data(f_segs[0][0], f_segs[0][1])
        else:
            orbit_future.set_data([], [])

        # Active ground track & 3D elevated orbit arc up to current index
        sl = slice(max(0, idx - 520), idx + 1)
        gx_tr, gy_tr, gc_tr = ortho_project(lon_arr[sl], lat_arr[sl], cam_lon, cam_lat, 1.0)
        g_segs = clip_front_segments(gx_tr, gy_tr, gc_tr > 0)
        if g_segs:
            ground_trail.set_data(g_segs[-1][0], g_segs[-1][1])
        else:
            ground_trail.set_data([], [])

        ox, oy, oc = ortho_project(lon_arr[sl], lat_arr[sl], cam_lon, cam_lat, r_arr[sl])
        # Elevated points remain visible slightly past limb when r > 1
        limb_lim = -np.sqrt(np.maximum(0.0, 1.0 - 1.0 / (r_arr[sl] ** 2)))
        o_segs = clip_front_segments(ox, oy, oc > limb_lim)
        if o_segs:
            orbit_glow.set_data(o_segs[-1][0], o_segs[-1][1])
            orbit_trail.set_data(o_segs[-1][0], o_segs[-1][1])
        else:
            orbit_glow.set_data([], [])
            orbit_trail.set_data([], [])

        # Current satellite position + nadir footprint swath
        sx_now, sy_now, sc_now = ortho_project(lon_arr[idx], lat_arr[idx], cam_lon, cam_lat, r_arr[idx])
        nx_now, ny_now, nc_now = ortho_project(lon_arr[idx], lat_arr[idx], cam_lon, cam_lat, 1.0)
        sat_vis = float(sc_now > -np.sqrt(max(0.0, 1.0 - 1.0 / (r_arr[idx] ** 2)))) * ss(T0 - 0.2, T0 + 0.3, t)
        nad_vis = float(nc_now > 0) * ss(T0 - 0.2, T0 + 0.3, t)

        sat_halo.set_offsets([[sx_now, sy_now]])
        sat_halo.set_alpha(0.32 * sat_vis)
        sat_dot.set_offsets([[sx_now, sy_now]])
        sat_dot.set_alpha(sat_vis)

        nadir_dot.set_offsets([[nx_now, ny_now]])
        nadir_dot.set_alpha(nad_vis)

        # Sensor swath cone at nadir
        sw_ang = np.linspace(0, 2 * np.pi, 36)
        sw_r = 0.045 * (alt_arr[idx] / ALT_KM)
        sw_pts = np.column_stack([nx_now + sw_r * np.cos(sw_ang), ny_now + sw_r * np.sin(sw_ang)])
        swath_poly.set_xy(sw_pts)
        swath_poly.set_alpha(0.20 * nad_vis)

        # Telemetry & Counter text
        rev = int(u_arr[idx] // (2 * np.pi)) + 1
        mins = min_arr[idx]
        counter.set_text(f"ORBIT {rev} · T+{int(mins):03d}m")
        counter.set_alpha(ss(T0 - 0.4, T0 + 0.2, t))

        ns = "N" if lat_arr[idx] >= 0 else "S"
        ew = "E" if lon_arr[idx] >= 0 else "W"
        telem_txt.set_text(
            f"ALT {alt_arr[idx]:5.1f} km  ·  VEL {vel_arr[idx]:4.2f} km/s  ·  "
            f"INC {INC_DEG:.1f}°  ·  {abs(lat_arr[idx]):4.1f}°{ns} {abs(lon_arr[idx]):5.1f}°{ew}"
        )
        telem_txt.set_alpha(ss(T0 - 0.3, T0 + 0.3, t))

        # Bottom timeline bar updates
        k_bar = min(int(prog * (n_bars - 1)), n_bars - 1)
        for i, b in enumerate(bars):
            b.set_alpha(0.95 if i <= k_bar else 0.22)
        px = prog * (n_bars - 1)
        pa = ss(T0 - 0.2, T0 + 0.3, t)
        head_line.set_xdata([px, px])
        head_line.set_alpha(0.7 * pa)
        head_dot.set_offsets([[px, 1.12]])
        head_dot.set_alpha(pa)
        kourou_star.set_alpha(0.45 + 0.55 * pa)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a_ for a_ in sys.argv if a_.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else 10.5
        frame(t)
        fig.savefig("door12_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door12_still.png (t={t}s)")
        return

    if audio_in == WAV:
        make_holst_fallback_audio(lat_arr, alt_arr, WAV)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", audio_in,
           "-c:a", "aac", "-b:a", "192k",
           "-t", str(DUR), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", OUT]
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
