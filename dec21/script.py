"""
#AdventOfGIS | Door 21: Spatial Scatter & Trendline | Mauna Loa CO2 curve, Hawaii
Same layout as doors 4-20 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models spatial observation samples around Mauna Loa (~19.54° N, 155.58° W) paired with
a seasonal + secular CO2 trendline curve, animated as the observation series and trend
fit sweep across the domain.

Usage:
  python 21.py --still        # preview PNG
  python 21.py --still=11.0   # preview at t = 11.0 s
  python 21.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# ---------------------------------------------------------------- config
DOOR_NUM = 21
PLACE = "Mauna Loa CO2 curve, Hawaii"
WHAT = "Spatial sample scatter & atmospheric CO2 trendline"
AUDIO = "Aloha_Oe.mp3"
AUDIO_START = "00:01:38"
OUT = f"door{DOOR_NUM:02d}_mauna_loa_co2.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
MAX_DRAW = 2200
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "co2_trend", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def build_mauna_loa_scatter_and_trend(n_pts=MAX_DRAW, seed=21):
    """
    Generates spatial observation points across the Mauna Loa slope/caldera domain (in km)
    along with a multi-year seasonal + long-term CO2 trendline (in ppm) mapped onto the frame.
    """
    rng = np.random.default_rng(seed)

    # Local spatial domain around Mauna Loa (~19.54° N, 155.58° W): 240 km x 160 km
    sx_max, sy_max = 240.0, 160.0

    # Subtle volcanic flank contours & caldera ring cue
    gx = np.linspace(0.0, sx_max, 140)
    gy = np.linspace(0.0, sy_max, 100)
    GX, GY = np.meshgrid(gx, gy)
    volcano_h = np.exp(-(((GX - 120.0) / 58.0) ** 2 + ((GY - 84.0) / 46.0) ** 2))

    # Spatial scatter samples (denser toward upper volcanic flanks & observatory sector)
    r_frac = rng.beta(1.4, 1.8, size=n_pts)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)
    px = 120.0 + r_frac * 108.0 * np.cos(theta) + rng.normal(0.0, 4.0, size=n_pts)
    py = 84.0 + r_frac * 68.0 * np.sin(theta) + rng.normal(0.0, 3.0, size=n_pts)
    px = np.clip(px, 8.0, sx_max - 8.0)
    py = np.clip(py, 10.0, sy_max - 10.0)
    pts = np.column_stack([px, py])

    # Time index u in [0..1] across multi-decadal series for scatter & trendline
    u_pts = np.clip((px - 8.0) / max(sx_max - 16.0, 1.0), 0.0, 1.0)
    # Keeling-like secular rise + annual breathing cycle (in ppm)
    ppm_base = 316.0 + 112.0 * (u_pts ** 1.12)
    ppm_seasonal = 3.2 * np.sin(2.0 * np.pi * 18.0 * u_pts - 0.8)
    ppm_vals = ppm_base + ppm_seasonal + rng.normal(0.0, 0.85, size=n_pts)

    # Trendline curve across u in [0..1]
    n_tr = 360
    u_tr = np.linspace(0.0, 1.0, n_tr)
    tr_x = 12.0 + (sx_max - 24.0) * u_tr
    tr_ppm_osc = 316.0 + 112.0 * (u_tr ** 1.12) + 3.2 * np.sin(2.0 * np.pi * 18.0 * u_tr - 0.8)
    tr_ppm_smooth = 316.0 + 112.0 * (u_tr ** 1.12)

    # Observatory / summit reference anchor
    anchor = np.array([120.0, 84.0])

    return (
        pts, ppm_vals, u_pts,
        tr_x, tr_ppm_osc, tr_ppm_smooth,
        GX, GY, volcano_h, anchor, sx_max, sy_max,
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
        pts, ppm_vals, u_pts,
        tr_x, tr_ppm_osc, tr_ppm_smooth,
        GX, GY, volcano_h, anchor, sx_max, sy_max,
    ) = build_mauna_loa_scatter_and_trend(n_pts=MAX_DRAW, seed=21)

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

    p_min = float(np.min(tr_ppm_smooth))
    p_max = float(np.max(tr_ppm_osc))
    p_norm = np.clip((ppm_vals - p_min) / max(p_max - p_min, 1e-6), 0.0, 1.0)
    cmap_rgb = CMAP(p_norm)[:, :3]
    base_c = np.array(to_rgb("#b9c4f2"))
    pink_c = np.array(to_rgb(PINK))

    # Map CO2 trendline onto a clean overlay curve band across the domain
    trend_y_base = y0 + 0.14 * (y1 - y0)
    trend_y_amp = 0.62 * (y1 - y0)
    tr_y_osc = trend_y_base + trend_y_amp * np.clip((tr_ppm_osc - p_min) / max(p_max - p_min, 1e-6), 0.0, 1.0)
    tr_y_smooth = trend_y_base + trend_y_amp * np.clip((tr_ppm_smooth - p_min) / max(p_max - p_min, 1e-6), 0.0, 1.0)

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_FIT0, T_FIT1 = R + 0.3, R + 11.5
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    # Subtle volcanic flank contours & graticule
    contour_set = ax.contour(
        GX, GY, volcano_h,
        levels=5, colors="#ffffff", linewidths=0.7, linestyles="-", alpha=0.0, zorder=1,
    )
    for gx_line in np.arange(40.0, 220.0, 40.0):
        ax.plot([gx_line, gx_line], [y0, y1], color="#1d2247", lw=0.6, ls=":", alpha=0.50, zorder=0)
    for gy_line in np.arange(30.0, 150.0, 30.0):
        ax.plot([x0, x1], [gy_line, gy_line], color="#1d2247", lw=0.6, ls=":", alpha=0.50, zorder=0)

    sc = ax.scatter(
        pts[:, 0], pts[:, 1],
        s=np.full(n_all, 10.0, dtype=float),
        c=np.zeros((n_all, 4)),
        linewidths=0,
        zorder=3,
    )

    # Secular trendline (smooth) & seasonal curve (oscillating)
    (smooth_glow,) = ax.plot([], [], color=TEAL, lw=6.5, alpha=0.0, zorder=4)
    (smooth_line,) = ax.plot([], [], color=TEAL, lw=2.0, ls="--", alpha=0.0, zorder=5)
    (osc_glow,) = ax.plot([], [], color=PINK, lw=7.0, alpha=0.0, zorder=5)
    (osc_line,) = ax.plot([], [], color=GOLD, lw=2.2, alpha=0.0, zorder=6)

    ax.set_aspect("equal")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    th = np.linspace(0, 2 * np.pi, 240)
    rings = []
    for delay, col in ((0.0, PINK), (0.5, TEAL)):
        (g,) = ax.plot([], [], color=col, lw=9, alpha=0, zorder=7)
        (l,) = ax.plot([], [], color=col, lw=2.2, alpha=0, zorder=7)
        rings.append((g, l, delay))

    rad0 = (x1 - x0) * 0.014
    (cur_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    cur_dot = ax.scatter([tr_x[0]], [tr_y_osc[0]], s=30, c="#ffffff", alpha=0, zorder=9)
    cur_txt = ax.annotate(
        "",
        (tr_x[0], tr_y_osc[0]),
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
        0.06, 0.93, f"Spatial Scatter & Trendline · {PLACE}",
        color="white", size=16, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Atmospheric CO2 samples & seasonal trend across Mauna Loa",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, "Ping  →  Mauna Loa Observatory (19.54°N, 155.58°W)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Spatial Scatter & Trendline | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Queen Liliʻuokalani, Aloha ʻOe",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "CO2 level", color=TXT, size=11, va="center")
    fig.text(0.242, ly, f"{p_min:.0f} ppm", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.250, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.408, ly, f"{p_max:.0f} ppm", color=TXT, size=11, va="center")
    span_txt = fig.text(0.515, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    m_tr = len(tr_x)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        base_geo = ss(0.1, 1.3, t)
        contour_set.set_alpha(0.28 * base_geo)

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        fit_p = ss(T_FIT0, T_FIT1, t)
        k_idx = max(2, int(round(fit_p * (m_tr - 1))))

        # Points swept up to current trend horizon
        swept_mask = (u_pts <= fit_p).astype(float)
        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax))
        front = np.exp(-(((r - ping_dist) / (0.03 * rmax)) ** 2)) if R else np.zeros(n_all)

        w_col = ss(T_FIT0, T_FIT1, t)
        col_base = base_c[None, :] * (1.0 - w_col) + cmap_rgb * w_col
        col = col_base * (1.0 - front[:, None]) + pink_c[None, :] * front[:, None]

        sz_arr = 7.5 + (2.0 + 6.5 * swept_mask) * w_col + 1.5 * beat * front
        a = np.clip(reveal * (0.22 + 0.65 * swept_mask * w_col + 0.20 * (1.0 - w_col)) + 0.45 * front * reveal, 0, 1)
        sc.set_sizes(sz_arr)
        sc.set_facecolors(np.c_[col, a])

        cur_ppm = float(tr_ppm_osc[min(k_idx, m_tr - 1)])
        counter.set_text(f"{cur_ppm:.1f} ppm")

        fit_a = ss(T_FIT0 - 0.2, T_FIT0 + 0.9, t)
        if k_idx >= 2:
            smooth_glow.set_data(tr_x[:k_idx + 1], tr_y_smooth[:k_idx + 1])
            smooth_glow.set_alpha(0.20 * fit_a * (0.8 + 0.2 * beat))
            smooth_line.set_data(tr_x[:k_idx + 1], tr_y_smooth[:k_idx + 1])
            smooth_line.set_alpha(0.88 * fit_a)

            osc_glow.set_data(tr_x[:k_idx + 1], tr_y_osc[:k_idx + 1])
            osc_glow.set_alpha(0.22 * fit_a * (0.75 + 0.25 * beat))
            osc_line.set_data(tr_x[:k_idx + 1], tr_y_osc[:k_idx + 1])
            osc_line.set_alpha(0.95 * fit_a)

        cx, cy = tr_x[min(k_idx, m_tr - 1)], tr_y_osc[min(k_idx, m_tr - 1)]
        rp = rad0 * (1 + 0.55 * beat)
        cur_ring.set_data(cx + rp * np.cos(th), cy + rp * np.sin(th))
        cur_ring.set_alpha(fit_a * (0.5 + 0.5 * beat))
        cur_dot.set_offsets([[cx, cy]])
        cur_dot.set_alpha(fit_a)
        cur_txt.set_position((cx, cy))
        cur_txt.set_text(f"{cur_ppm:.1f} ppm")
        cur_txt.set_alpha(fit_a)

        if t >= T_FIT0 - 0.1:
            bw_txt.set_text(f"Trendline fit · {fit_p * 100:3.0f}% across series")
            bw_txt.set_alpha(ss(T_FIT0 - 0.3, T_FIT0 + 0.5, t))
            span_txt.set_text(f"·  +{p_max - p_min:.0f} ppm rise")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_FIT0 + 0.55 * (T_FIT1 - T_FIT0)
        frame(t)
        fig.savefig("door21_mauna_loa_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door21_mauna_loa_still.png (t={t}s, {n_all:,} samples)")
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
