"""
#AdventOfGIS | Door 23: Compass Rose & Swinging Needle | Magnetic North Pole (drifting)
Same layout as doors 4-22 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models the drifting Magnetic North Pole across the Arctic polar cap (~1900 to 2026)
paired with an animated compass rose and swinging magnetic needle tracking the pole's
bearing and drift rate, surrounded by geomagnetic observation sites.

Usage:
  python 23.py --still        # preview PNG
  python 23.py --still=11.0   # preview at t = 11.0 s
  python 23.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# ---------------------------------------------------------------- config
DOOR_NUM = 23
PLACE = "Magnetic North Pole (drifting)"
WHAT = "Arctic magnetic pole drift track & compass declination"
AUDIO = "Dance_of_the_Sugar_Plum_Fairy.mp3"
AUDIO_START = "00:01:38"
OUT = f"door{DOOR_NUM:02d}_magnetic_north_pole.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
MAX_DRAW = 2000
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "pole_drift", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- polar & drift data
def latlon_to_polar_xy(lat_deg, lon_deg):
    """
    Azimuthal equidistant polar projection centered at Geographic North Pole (90°N),
    with 0°E at bottom (-y), 90°E at right (+x), 180° at top (+y), -90°W at left (-x).
    Returns coordinates in km from Geographic North Pole.
    """
    colat_km = (90.0 - np.asarray(lat_deg, dtype=float)) * 111.32
    lon_rad = np.deg2rad(np.asarray(lon_deg, dtype=float))
    x = colat_km * np.sin(lon_rad)
    y = -colat_km * np.cos(lon_rad)
    return x, y


def build_magnetic_pole_data(n_pts=MAX_DRAW, seed=23):
    """
    Builds historical/modeled Magnetic North Pole drift waypoints (1900 -> 2026)
    in polar azimuthal coordinates, interpolated track, and geomagnetic sample field.
    """
    rng = np.random.default_rng(seed)

    # Approximate historical/WMM positions (year, lat_N, lon_E)
    waypoints = np.array([
        [1900.0, 70.5, -96.2],
        [1920.0, 71.3, -97.5],
        [1940.0, 72.8, -99.8],
        [1960.0, 75.1, -101.0],
        [1975.0, 76.4, -101.6],
        [1985.0, 77.6, -103.2],
        [1995.0, 78.9, -105.4],
        [2001.0, 81.3, -110.8],
        [2007.0, 83.9, -120.7],
        [2013.0, 86.1, -148.0],
        [2019.0, 86.5, 172.6],
        [2026.0, 85.8, 139.2],
    ], dtype=float)

    years_wp = waypoints[:, 0]
    px_wp, py_wp = latlon_to_polar_xy(waypoints[:, 1], waypoints[:, 2])

    # Dense smooth interpolation across 1900..2026
    n_tr = 360
    years_tr = np.linspace(1900.0, 2026.0, n_tr)
    u_wp = (years_wp - 1900.0) / 126.0
    u_tr = (years_tr - 1900.0) / 126.0
    tr_x = np.interp(u_tr, u_wp, px_wp)
    tr_y = np.interp(u_tr, u_wp, py_wp)
    track = np.column_stack([tr_x, tr_y])

    # Geomagnetic observation grid across the Arctic polar cap (radius <= 2400 km)
    r_pts = 2450.0 * np.sqrt(rng.uniform(0.02, 1.0, size=n_pts))
    ang_pts = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)
    pts = np.column_stack([r_pts * np.cos(ang_pts), r_pts * np.sin(ang_pts)])

    # Associate each point with nearest drift epoch along track
    diff_x = pts[:, 0:1] - tr_x[None, :]
    diff_y = pts[:, 1:2] - tr_y[None, :]
    dists = np.hypot(diff_x, diff_y)
    nearest_idx = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(n_pts), nearest_idx]
    pt_epoch = u_tr[nearest_idx]

    return waypoints, track, years_tr, pts, pt_epoch, min_dist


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
    waypoints, track, years_tr, pts, pt_epoch, min_dist = build_magnetic_pole_data(n_pts=MAX_DRAW, seed=23)

    n_all = len(pts)

    # Polar domain centered near Geographic North Pole (0, 0)
    lim = 2550.0
    x0, y0, x1, y1 = -lim, -lim, lim, lim

    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2.0
        x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2.0
        y0 -= d; y1 += d

    # Geographic North Pole anchor at origin (0, 0)
    anchor = np.array([0.0, 0.0])
    ping_dist = np.hypot(pts[:, 0] - anchor[0], pts[:, 1] - anchor[1])
    rmax = max(np.hypot(cx - anchor[0], cy - anchor[1]) for cx in (x0, x1) for cy in (y0, y1))

    cmap_rgb = CMAP(pt_epoch)[:, :3]
    base_c = np.array(to_rgb("#b9c4f2"))
    pink_c = np.array(to_rgb(PINK))

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_DRIFT0, T_DRIFT1 = R + 0.3, R + 12.0
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    th = np.linspace(0, 2 * np.pi, 360)

    # Polar latitude rings (85°N, 80°N, 75°N, 70°N) & meridian spokes
    lat_circles = []
    for lat_v in (85.0, 80.0, 75.0, 70.0):
        rad_lat = (90.0 - lat_v) * 111.32
        (lc,) = ax.plot(rad_lat * np.cos(th), rad_lat * np.sin(th), color="#232a5c", lw=0.85, ls=":", alpha=0.0, zorder=1)
        lat_circles.append(lc)

    spoke_lines = []
    for deg in range(0, 360, 30):
        rad_a = np.deg2rad(deg)
        (sp,) = ax.plot([0.0, 2350.0 * np.cos(rad_a)], [0.0, 2350.0 * np.sin(rad_a)], color="#1d2247", lw=0.65, ls=":", alpha=0.0, zorder=0)
        spoke_lines.append(sp)

    # Compass rose outer ring & cardinal ticks centered at Geographic North Pole (0, 0)
    rose_r = 2280.0
    (rose_outer,) = ax.plot(rose_r * np.cos(th), rose_r * np.sin(th), color=TEAL, lw=1.2, alpha=0.0, zorder=2)
    (rose_inner,) = ax.plot((rose_r - 90.0) * np.cos(th), (rose_r - 90.0) * np.sin(th), color="#5c6bc0", lw=0.7, alpha=0.0, zorder=2)

    card_txts = []
    for lbl, cx_c, cy_c in (
        ("180°", 0.0, rose_r + 130.0),
        ("0°", 0.0, -rose_r - 150.0),
        ("90°E", rose_r + 170.0, 0.0),
        ("90°W", -rose_r - 185.0, 0.0),
    ):
        ct = ax.text(cx_c, cy_c, lbl, color=TXT, size=9, ha="center", va="center", weight="bold", alpha=0, zorder=5)
        card_txts.append(ct)

    # Full drift path ghost + active drift trail
    (drift_ghost,) = ax.plot(track[:, 0], track[:, 1], color="#6c78b8", lw=1.1, ls="--", alpha=0.0, zorder=2)
    (drift_glow,) = ax.plot([], [], color=PINK, lw=7.5, alpha=0.0, zorder=4)
    (drift_line,) = ax.plot([], [], color=GOLD, lw=2.4, alpha=0.0, zorder=5)

    sc = ax.scatter(
        pts[:, 0], pts[:, 1],
        s=np.full(n_all, 10.0, dtype=float),
        c=np.zeros((n_all, 4)),
        linewidths=0,
        zorder=3,
    )

    # Swinging compass needle rooted at Geographic North Pole pointing toward drifting Magnetic North
    (needle_glow,) = ax.plot([], [], color=PINK, lw=8.0, alpha=0.0, zorder=6)
    (needle_north,) = ax.plot([], [], color=PINK, lw=2.8, alpha=0.0, zorder=7)
    (needle_south,) = ax.plot([], [], color=TEAL, lw=2.2, ls="-", alpha=0.0, zorder=7)
    pivot_dot = ax.scatter([0.0], [0.0], s=42, c="#ffffff", edgecolors=TEAL, linewidths=1.2, alpha=0, zorder=9)

    ax.set_aspect("equal")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    rings = []
    for delay, col in ((0.0, PINK), (0.5, TEAL)):
        (g,) = ax.plot([], [], color=col, lw=9, alpha=0, zorder=7)
        (l,) = ax.plot([], [], color=col, lw=2.2, alpha=0, zorder=7)
        rings.append((g, l, delay))

    rad0 = 130.0
    (pole_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    pole_dot = ax.scatter([track[0, 0]], [track[0, 1]], s=34, c=GOLD, edgecolors="#ffffff", linewidths=1.0, alpha=0, zorder=9)
    pole_txt = ax.annotate(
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
        0.06, 0.93, f"Compass & Needle · {PLACE}",
        color="white", size=20, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Polar drift trajectory (1900–2026) & swinging magnetic needle",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, "Ping  →  Arctic Polar Cap (90.00°N)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Compass Rose & Swinging Needle | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Pyotr Tchaikovsky, Dance of the Sugar Plum Fairy",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Drift epoch", color=TXT, size=11, va="center")
    fig.text(0.228, ly, "1900", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.236, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.395, ly, "2026", color=TXT, size=11, va="center")
    az_txt = fig.text(0.460, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    m_tr = len(track)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        base_geo = ss(0.1, 1.3, t)
        for lc in lat_circles:
            lc.set_alpha(0.45 * base_geo)
        for sp in spoke_lines:
            sp.set_alpha(0.40 * base_geo)
        rose_outer.set_alpha(0.48 * base_geo)
        rose_inner.set_alpha(0.30 * base_geo)
        for ct in card_txts:
            ct.set_alpha(0.75 * base_geo)
        drift_ghost.set_alpha(0.38 * base_geo)

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        drift_p = ss(T_DRIFT0, T_DRIFT1, t)
        k_idx = max(2, int(round(drift_p * (m_tr - 1))))

        # Proximity of points to active pole position & epoch mask
        px_cur, py_cur = track[min(k_idx, m_tr - 1)]
        d_cur = np.hypot(pts[:, 0] - px_cur, pts[:, 1] - py_cur)
        prox = np.clip(1.0 - d_cur / 1100.0, 0.0, 1.0)
        epoch_mask = (pt_epoch <= drift_p).astype(float)

        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax))
        front = np.exp(-(((r - ping_dist) / (0.03 * rmax)) ** 2)) if R else np.zeros(n_all)

        w_col = ss(T_DRIFT0, T_DRIFT1, t)
        col_base = base_c[None, :] * (1.0 - w_col) + cmap_rgb * w_col
        col = col_base * (1.0 - front[:, None]) + pink_c[None, :] * front[:, None]

        sz_arr = 7.0 + (2.0 + 7.5 * prox * epoch_mask) * w_col + 1.5 * beat * front
        a = np.clip(reveal * (0.22 + 0.65 * epoch_mask * (0.4 + 0.6 * prox) * w_col + 0.22 * (1.0 - w_col)) + 0.45 * front * reveal, 0, 1)
        sc.set_sizes(sz_arr)
        sc.set_facecolors(np.c_[col, a])

        cur_year = int(round(years_tr[min(k_idx, m_tr - 1)]))
        counter.set_text(f"Year {cur_year}")

        drift_a = ss(T_DRIFT0 - 0.2, T_DRIFT0 + 0.9, t)
        if k_idx >= 2:
            drift_glow.set_data(track[:k_idx + 1, 0], track[:k_idx + 1, 1])
            drift_glow.set_alpha(0.24 * drift_a * (0.75 + 0.25 * beat))
            drift_line.set_data(track[:k_idx + 1, 0], track[:k_idx + 1, 1])
            drift_line.set_alpha(0.94 * drift_a)

        # Swinging compass needle bearing toward current Magnetic North Pole (+ subtle damped oscillation)
        base_ang = np.arctan2(py_cur, px_cur)
        damped_osc = 0.14 * np.exp(-2.2 * drift_p) * np.sin(2.0 * np.pi * 3.5 * t)
        needle_ang = base_ang + damped_osc

        n_len = 2120.0
        s_len = 1350.0
        nx_tip, ny_tip = n_len * np.cos(needle_ang), n_len * np.sin(needle_ang)
        sx_tip, sy_tip = -s_len * np.cos(needle_ang), -s_len * np.sin(needle_ang)

        needle_glow.set_data([0.0, nx_tip], [0.0, ny_tip])
        needle_glow.set_alpha(0.22 * drift_a * (0.8 + 0.2 * beat))
        needle_north.set_data([0.0, nx_tip], [0.0, ny_tip])
        needle_north.set_alpha(0.92 * drift_a)
        needle_south.set_data([0.0, sx_tip], [0.0, sy_tip])
        needle_south.set_alpha(0.65 * drift_a)
        pivot_dot.set_alpha(base_geo)

        rp = rad0 * (1.0 + 0.55 * beat)
        pole_ring.set_data(px_cur + rp * np.cos(th), py_cur + rp * np.sin(th))
        pole_ring.set_alpha(drift_a * (0.55 + 0.45 * beat))
        pole_dot.set_offsets([[px_cur, py_cur]])
        pole_dot.set_alpha(drift_a)
        pole_txt.set_position((px_cur, py_cur))
        pole_txt.set_text(f"N_mag · {cur_year}")
        pole_txt.set_alpha(drift_a)

        # Azimuth bearing (0° = prime meridian down, clockwise)
        az_deg = (np.rad2deg(np.arctan2(px_cur, -py_cur))) % 360.0
        if t >= T_DRIFT0 - 0.1:
            bw_txt.set_text(f"Magnetic pole drift · {drift_p * 100:3.0f}% (1900 → {cur_year})")
            bw_txt.set_alpha(ss(T_DRIFT0 - 0.3, T_DRIFT0 + 0.5, t))
            az_txt.set_text(f"·  bearing {az_deg:5.1f}°")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_DRIFT0 + 0.55 * (T_DRIFT1 - T_DRIFT0)
        frame(t)
        fig.savefig("door23_magnetic_pole_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door23_magnetic_pole_still.png (t={t}s, {n_all:,} samples)")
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
