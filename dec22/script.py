"""
#AdventOfGIS | Door 22: Location Pin & Ground Ripples | San Francisco, 1906 earthquake
Same layout as doors 4-21 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models a seismic location pin and propagating ground ripples across San Francisco
(~37.77° N, 122.42° W) for the 1906 earthquake, coloring urban observation/grid sites
by ground-wave attenuation & seismic intensity as ripples expand outward.

Usage:
  python 22.py --still        # preview PNG
  python 22.py --still=11.0   # preview at t = 11.0 s
  python 22.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# ---------------------------------------------------------------- config
DOOR_NUM = 22
PLACE = "San Francisco, 1906 earthquake"
WHAT = "Epicenter location pin & propagating ground ripples"
AUDIO = "Maple_Leaf_Rag.mp3"
AUDIO_START = "00:01:38"
OUT = f"door{DOOR_NUM:02d}_sf_1906_quake.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
MAX_DRAW = 2500
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "seismic_ripple", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def build_sf_1906_domain(n_pts=MAX_DRAW, seed=22):
    """
    Generates a stylized San Francisco peninsula domain (in km), street grid / fault trace cues,
    urban sampling sites, and distance/intensity fields relative to the epicenter pin.
    """
    rng = np.random.default_rng(seed)

    sx_max, sy_max = 240.0, 160.0

    # Stylized peninsula coastline & San Andreas fault corridor
    coast = np.array([
        [24.0, 12.0], [38.0, 38.0], [52.0, 68.0], [72.0, 102.0],
        [96.0, 134.0], [124.0, 148.0], [156.0, 142.0], [182.0, 122.0],
        [192.0, 96.0], [186.0, 66.0], [174.0, 34.0], [154.0, 14.0],
        [24.0, 12.0],
    ], dtype=float)

    fault = np.column_stack([
        np.linspace(12.0, 210.0, 160),
        18.0 + 118.0 * np.linspace(0.0, 1.0, 160) + 6.0 * np.sin(2.5 * np.pi * np.linspace(0.0, 1.0, 160)),
    ])

    # Urban / regional observation sites concentrated across the peninsula & bay area
    px = rng.normal(122.0, 44.0, size=n_pts)
    py = rng.normal(82.0, 32.0, size=n_pts)
    px = np.clip(px, 10.0, sx_max - 10.0)
    py = np.clip(py, 12.0, sy_max - 12.0)
    pts = np.column_stack([px, py])

    # Epicenter / location pin in San Francisco area
    pin = np.array([122.0, 86.0])
    dist_km = np.hypot(pts[:, 0] - pin[0], pts[:, 1] - pin[1])

    # Normalized ground intensity (highest near pin, attenuating outward)
    max_d = max(float(np.max(dist_km)), 1.0)
    intensity = np.clip(np.exp(-dist_km / (0.55 * max_d)), 0.0, 1.0)

    return coast, fault, pts, dist_km, intensity, pin, sx_max, sy_max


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
    coast, fault, pts, dist_km, intensity, pin, sx_max, sy_max = build_sf_1906_domain(n_pts=MAX_DRAW, seed=22)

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

    rmax = max(np.hypot(cx - pin[0], cy - pin[1]) for cx in (x0, x1) for cy in (y0, y1))

    cmap_rgb = CMAP(intensity ** 0.75)[:, :3]
    base_c = np.array(to_rgb("#b9c4f2"))
    pink_c = np.array(to_rgb(PINK))

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_RIP0, T_RIP1 = R + 0.3, R + 12.0
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    # Subtle graticule, peninsula outline & fault line
    for gx_line in np.arange(40.0, 220.0, 40.0):
        ax.plot([gx_line, gx_line], [y0, y1], color="#1d2247", lw=0.6, ls=":", alpha=0.50, zorder=0)
    for gy_line in np.arange(30.0, 150.0, 30.0):
        ax.plot([x0, x1], [gy_line, gy_line], color="#1d2247", lw=0.6, ls=":", alpha=0.50, zorder=0)

    (coast_glow,) = ax.plot(coast[:, 0], coast[:, 1], color=TEAL, lw=5.0, alpha=0.0, zorder=1)
    (coast_line,) = ax.plot(coast[:, 0], coast[:, 1], color=TEAL, lw=1.2, alpha=0.0, zorder=2)
    (fault_line,) = ax.plot(fault[:, 0], fault[:, 1], color="#ff2e97", lw=1.1, ls="--", alpha=0.0, zorder=2)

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

    # Expanding ground ripples + location pin marker
    th = np.linspace(0, 2 * np.pi, 240)
    n_ripples = 5
    ripple_lines = []
    for k in range(n_ripples):
        col = PINK if (k % 2 == 0) else TEAL
        (rg,) = ax.plot([], [], color=col, lw=8.0, alpha=0, zorder=4)
        (rl,) = ax.plot([], [], color=col, lw=2.0, alpha=0, zorder=5)
        ripple_lines.append((rg, rl, k))

    rad0 = (x1 - x0) * 0.015
    (pin_ring,) = ax.plot([], [], color="#ffffff", lw=1.8, alpha=0, zorder=8)
    pin_dot = ax.scatter([pin[0]], [pin[1]], s=36, c=GOLD, edgecolors="#ffffff", linewidths=1.0, alpha=0, zorder=9)
    pin_txt = ax.annotate(
        "Epicenter · San Francisco (1906)",
        (pin[0], pin[1]),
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
        0.06, 0.93, f"Location Pin & Ripples · {PLACE}",
        color="white", size=16, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Seismic ground ripples & wave attenuation from the epicenter",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, "Ping  →  San Francisco (37.77°N, 122.42°W)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Location Pin & Ground Ripples | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Scott Joplin, Maple Leaf Rag",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Wave intensity", color=TXT, size=11, va="center")
    fig.text(0.242, ly, "low", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.250, ly - 0.007, 0.145, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.403, ly, "high", color=TXT, size=11, va="center")
    front_txt = fig.text(0.465, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        base_geo = ss(0.1, 1.3, t)
        coast_glow.set_alpha(0.14 * base_geo * (0.8 + 0.2 * beat))
        coast_line.set_alpha(0.50 * base_geo)
        fault_line.set_alpha(0.42 * base_geo)

        rip_p = ss(T_RIP0, T_RIP1, t)
        wave_front = rmax * (0.06 + 0.94 * rip_p) if t >= R else rmax * ss(0.3, R + 0.3, t)

        # Propagating ground ripples
        rip_a = ss(0.3, 1.0, t)
        for rg, rl, k in ripple_lines:
            phase = (rip_p * 2.4 - k * 0.28) % 1.0
            rad_k = rmax * (0.05 + 0.95 * phase)
            fade_k = np.sin(np.pi * phase) * (0.55 + 0.45 * beat)
            xs_r = pin[0] + rad_k * np.cos(th)
            ys_r = pin[1] + rad_k * np.sin(th)
            rl.set_data(xs_r, ys_r)
            rl.set_alpha(0.75 * rip_a * fade_k)
            rg.set_data(xs_r, ys_r)
            rg.set_alpha(0.15 * rip_a * fade_k)

        if R and t < R + 0.5:
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        reveal = ss(0, 1, (wave_front - dist_km) / (0.07 * rmax))
        ring_pulse = np.exp(-(((wave_front - dist_km) / (0.045 * rmax)) ** 2))
        dyn_intensity = np.clip(intensity * (0.45 + 0.55 * (1.0 - np.clip(dist_km / max(wave_front, 1.0), 0.0, 1.0))) + 0.35 * ring_pulse, 0.0, 1.0)

        w_col = ss(0.2, T_RIP1, t)
        col_base = base_c[None, :] * (1.0 - w_col) + cmap_rgb * w_col
        col = col_base * (1.0 - 0.55 * ring_pulse[:, None]) + pink_c[None, :] * (0.55 * ring_pulse[:, None])

        sz_arr = 7.5 + (2.0 + 7.5 * dyn_intensity) * w_col + 2.5 * beat * ring_pulse
        a = np.clip(reveal * (0.28 + 0.62 * dyn_intensity) + 0.35 * ring_pulse * reveal, 0, 1)
        sc.set_sizes(sz_arr)
        sc.set_facecolors(np.c_[col, a])

        n_reached = int(np.sum(dist_km <= wave_front))
        counter.set_text(f"{n_reached:,} sites")

        pin_a = ss(0.2, 1.1, t)
        rp = rad0 * (1.0 + 0.55 * beat)
        pin_ring.set_data(pin[0] + rp * np.cos(th), pin[1] + rp * np.sin(th))
        pin_ring.set_alpha(pin_a * (0.55 + 0.45 * beat))
        pin_dot.set_alpha(pin_a)
        pin_txt.set_alpha(pin_a)

        if t >= T_RIP0 - 0.1:
            bw_txt.set_text(f"Ground ripples · {rip_p * 100:3.0f}% propagation")
            bw_txt.set_alpha(ss(T_RIP0 - 0.3, T_RIP0 + 0.5, t))
            front_txt.set_text(f"·  radius {wave_front:5.1f} km")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_RIP0 + 0.55 * (T_RIP1 - T_RIP0)
        frame(t)
        fig.savefig("door22_sf_1906_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door22_sf_1906_still.png (t={t}s, {n_all:,} sites)")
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
