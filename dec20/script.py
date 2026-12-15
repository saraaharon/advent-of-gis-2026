"""
#AdventOfGIS | Door 20: Seasonal Phenology Bars | Kyoto cherry blossoms
Same layout as doors 4-19 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models seasonal cherry blossom (sakura) phenology windows across Kyoto micro-sites
(~35.01° N, 135.77° E) along the annual calendar: dormancy -> bud swell -> kaika (first bloom)
-> mankai (full bloom peak) -> leaf & petal fall, animated as the seasonal sweep progresses.

Usage:
  python 20.py --still        # preview PNG
  python 20.py --still=11.0   # preview at t = 11.0 s
  python 20.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.collections import PolyCollection

# ---------------------------------------------------------------- config
DOOR_NUM = 20
PLACE = "Kyoto cherry blossoms"
WHAT = "Seasonal sakura phenology windows"
AUDIO = "Sakura_Sakura.mp3"
AUDIO_START = "00:0:00"
OUT = f"door{DOOR_NUM:02d}_kyoto_sakura.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "sakura_pheno", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- phenology data
def build_phenology_bars(n_sites=36, seed=20):
    """
    Generates seasonal phenology windows across Kyoto-area observation sites
    on a normalized [0..1] annual cycle (0.0 = Jan 1, ~0.22 = late Mar, ~0.27 = early Apr peak).
    Returns bar_starts, bar_ends, peak_t, site_labels, and highlight index.
    """
    rng = np.random.default_rng(seed)

    named_sites = [
        "Arashiyama", "Philosopher's Path", "Maruyama Park", "Kamo River",
        "Nijo Castle", "Heian Shrine", "Daigo-ji", "Ninagawa / Kamogawa",
        "Hirano Shrine", "Imperial Palace", "Uji River", "Kiyomizu",
        "Ginkaku-ji", "Kyoto Botanical", "Saga Torimoto", "Okazaki Canal",
        "Takaragaike", "Kurama Valley", "Katsura River", "Fushimi Moat",
        "Daitoku-ji", "Ryoan-ji", "Nanzen-ji", "Shoren-in",
        "Haradani", "Umekoji", "Keage Incline", "Kamigamo",
        "Shimogamo", "Toji Temple", "Byodoin", "Iwashimizu",
        "Matsuo Taisha", "Kokedera Slope", "Ohara", "Hozu Gorge",
    ]

    starts = []
    ends = []
    peaks = []
    labels = []

    for i in range(n_sites):
        # Gradual progression from warmer/sheltered city spots to slightly cooler/higher spots
        grad = i / max(n_sites - 1, 1)
        base_start = 0.17 + 0.11 * grad + rng.normal(0.0, 0.012)
        span = 0.095 + 0.045 * rng.uniform(0.0, 1.0)
        s_val = float(np.clip(base_start, 0.12, 0.42))
        e_val = float(np.clip(s_val + span, s_val + 0.05, 0.56))
        p_val = float(s_val + 0.52 * (e_val - s_val))

        starts.append(s_val)
        ends.append(e_val)
        peaks.append(p_val)
        labels.append(named_sites[i % len(named_sites)])

    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    peaks = np.asarray(peaks, dtype=float)

    # Sort by peak bloom timing so bars form a clean phenological cascade
    order = np.argsort(peaks)
    starts = starts[order]
    ends = ends[order]
    peaks = peaks[order]
    labels = [labels[idx] for idx in order]

    mankai_idx = int(len(peaks) // 2)
    return starts, ends, peaks, labels, mankai_idx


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
    starts, ends, peaks, labels, mankai_idx = build_phenology_bars(n_sites=36, seed=20)

    n_all = len(starts)

    # Domain in normalized annual time [0..1] (x) and row index (y)
    x0, x1 = 0.0, 1.0
    y0, y1 = -1.5, float(n_all) + 0.8

    # Anchor on the central mankai bar
    anchor = np.array([peaks[mankai_idx], float(mankai_idx)])
    row_ys = np.arange(n_all, dtype=float)
    bar_mid_xs = 0.5 * (starts + ends)
    ping_dist = np.hypot((bar_mid_xs - anchor[0]) * 180.0, (row_ys - anchor[1]) * 4.5)
    rmax = max(
        np.hypot((cx - anchor[0]) * 180.0, (cy - anchor[1]) * 4.5)
        for cx in (x0, x1) for cy in (y0, y1)
    )

    p_min, p_max = float(np.min(peaks)), float(np.max(peaks))
    p_norm = np.clip((peaks - p_min) / max(p_max - p_min, 1e-6), 0.0, 1.0)
    bar_rgb = CMAP(p_norm)[:, :3]
    base_c = np.array(to_rgb("#b9c4f2"))
    pink_c = np.array(to_rgb(PINK))

    # Build rectangular polygons for each phenology bar
    half_h = 0.34
    full_polys = []
    for i in range(n_all):
        y_lo = i - half_h
        y_hi = i + half_h
        full_polys.append(np.array([
            [starts[i], y_lo],
            [ends[i], y_lo],
            [ends[i], y_hi],
            [starts[i], y_hi],
        ], dtype=float))

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_SWEEP0, T_SWEEP1 = R + 0.3, R + 11.5
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.70])
    ax.set_facecolor(BG)

    # Subtle monthly gridlines across [0..1] annual cycle
    month_ticks = np.linspace(0.0, 1.0, 13)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", ""]
    for mt in month_ticks:
        ax.axvline(mt, color="#1d2247", lw=0.7, ls=":", alpha=0.65, zorder=0)

    # Spring / sakura window band (~0.18 to ~0.48)
    spring_band = plt.Rectangle(
        (0.18, y0), 0.30, y1 - y0,
        facecolor="#191138", edgecolor="none", alpha=0.0, zorder=0,
    )
    ax.add_patch(spring_band)

    # Faint track guidelines per site
    for i in range(n_all):
        ax.plot([x0, x1], [i, i], color="#171b38", lw=0.6, alpha=0.55, zorder=1)

    bar_coll = PolyCollection(
        full_polys,
        facecolors=np.zeros((n_all, 4)),
        edgecolors=np.zeros((n_all, 4)),
        linewidths=0.8,
        zorder=3,
    )
    ax.add_collection(bar_coll)

    # Peak bloom markers
    sc = ax.scatter(
        peaks, row_ys,
        s=np.full(n_all, 14.0, dtype=float),
        c=np.zeros((n_all, 4)),
        linewidths=0,
        zorder=4,
    )

    # Live seasonal cursor line
    (season_line,) = ax.plot([0.0, 0.0], [y0, y1], color="#ffffff", lw=1.5, alpha=0.0, zorder=6)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_yticks([])
    ax.set_xticks(month_ticks[:-1])
    ax.set_xticklabels(month_names[:-1], color=TXT, fontsize=9)
    ax.tick_params(axis="x", length=0, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Ping rings & highlight on central mankai site
    th = np.linspace(0, 2 * np.pi, 240)
    rings = []
    for delay, col in ((0.0, PINK), (0.5, TEAL)):
        (g,) = ax.plot([], [], color=col, lw=9, alpha=0, zorder=7)
        (l,) = ax.plot([], [], color=col, lw=2.2, alpha=0, zorder=7)
        rings.append((g, l, delay))

    (pk_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    pk_dot = ax.scatter([peaks[mankai_idx]], [float(mankai_idx)], s=28, c="#ffffff", alpha=0, zorder=9)
    pk_txt = ax.annotate(
        f"Mankai peak · {labels[mankai_idx]}",
        (peaks[mankai_idx], float(mankai_idx)),
        xytext=(12, 10),
        textcoords="offset points",
        ha="left",
        color="#ffffff",
        size=9.5,
        weight="bold",
        alpha=0,
        zorder=9,
    )

    title = fig.text(
        0.06, 0.93, f"Phenology Bars · {PLACE}",
        color="white", size=21, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Seasonal bloom windows & peak timing across Kyoto sites",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, f"Ping  →  {PLACE} (35.01°N, 135.77°E)", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Seasonal Phenology Bars | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Traditional, Sakura Sakura",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Peak bloom", color=TXT, size=11, va="center")
    fig.text(0.232, ly, "early", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.240, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.398, ly, "late", color=TXT, size=11, va="center")
    phase_txt = fig.text(0.455, ly, "", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    # Aspect-corrected radius for ping rings in data coordinates
    bbox = ax.get_position()
    ax_w_px = max(bbox.width * W, 1.0)
    ax_h_px = max(bbox.height * H, 1.0)
    sx_unit = ax_w_px / (x1 - x0)
    sy_unit = ax_h_px / (y1 - y0)
    rad_px = 15.0

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        base_a = ss(0.1, 1.3, t)
        spring_band.set_alpha(0.35 * base_a)

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a_r = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                rx = (rr / max(rmax, 1e-6)) * 0.45
                ry = (rr / max(rmax, 1e-6)) * 18.0
                xs_c = anchor[0] + rx * np.cos(th)
                ys_c = anchor[1] + ry * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a_r)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a_r)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        sweep_p = ss(T_SWEEP0, T_SWEEP1, t)
        # Map sweep progress across spring/early-summer window [0.14..0.56]
        cur_phase = 0.14 + 0.42 * sweep_p

        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax))
        front = np.exp(-(((r - ping_dist) / (0.03 * rmax)) ** 2)) if R else np.zeros(n_all)

        # Progress along each individual site's phenology window
        in_window = np.clip((cur_phase - starts) / np.maximum(ends - starts, 1e-6), 0.0, 1.0)
        w_col = ss(T_SWEEP0, T_SWEEP1, t)

        # Grow bar width smoothly as seasonal cursor crosses each bar
        grown_polys = []
        for i in range(n_all):
            s_i = starts[i]
            e_i = ends[i]
            reach_i = s_i + (e_i - s_i) * np.clip(0.15 + 0.85 * in_window[i], 0.0, 1.0)
            y_lo = i - half_h
            y_hi = i + half_h
            grown_polys.append(np.array([
                [s_i, y_lo],
                [reach_i, y_lo],
                [reach_i, y_hi],
                [s_i, y_hi],
            ], dtype=float))
        bar_coll.set_verts(grown_polys)

        col_base = base_c[None, :] * (1.0 - w_col) + bar_rgb * w_col
        col = col_base * (1.0 - front[:, None]) + pink_c[None, :] * front[:, None]

        face_a = np.clip(reveal * (0.25 + 0.55 * in_window * w_col + 0.25 * (1.0 - w_col)) + 0.35 * front * reveal, 0, 1)
        edge_a = np.clip(reveal * (0.55 + 0.40 * w_col), 0, 1)

        bar_coll.set_facecolors(np.c_[col, face_a])
        bar_coll.set_edgecolors(np.c_[col, edge_a])

        # Peak markers light up once seasonal cursor reaches peak_t
        peaked = (cur_phase >= peaks).astype(float)
        sz_arr = 10.0 + 10.0 * peaked * w_col + 2.5 * beat * front
        pt_a = np.clip(reveal * (0.25 + 0.70 * peaked * w_col) + 0.45 * front * reveal, 0, 1)
        sc.set_sizes(sz_arr)
        sc.set_facecolors(np.c_[col, pt_a])

        n_blooming = int(np.sum((cur_phase >= starts) & (cur_phase <= ends)))
        n_peaked = int(np.sum(cur_phase >= peaks))
        counter.set_text(f"{n_peaked}/{n_all} peaked")

        sweep_a = ss(T_SWEEP0 - 0.2, T_SWEEP0 + 0.9, t)
        season_line.set_data([cur_phase, cur_phase], [y0, y1])
        season_line.set_alpha(0.75 * sweep_a)

        pa_ = ss(T_SWEEP0 + 2.5, T_SWEEP0 + 4.0, t)
        rp_px = rad_px * (1.0 + 0.45 * beat)
        pk_ring.set_data(
            peaks[mankai_idx] + (rp_px / sx_unit) * np.cos(th),
            float(mankai_idx) + (rp_px / sy_unit) * np.sin(th),
        )
        pk_ring.set_alpha(pa_ * (0.5 + 0.5 * beat))
        pk_dot.set_alpha(pa_)
        pk_txt.set_alpha(pa_)

        if t >= T_SWEEP0 - 0.1:
            bw_txt.set_text(f"Seasonal sweep · {sweep_p * 100:3.0f}%  ({n_blooming} in bloom)")
            bw_txt.set_alpha(ss(T_SWEEP0 - 0.3, T_SWEEP0 + 0.5, t))
            phase_txt.set_text(f"·  cycle {cur_phase * 100:4.1f}%")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_SWEEP0 + 0.55 * (T_SWEEP1 - T_SWEEP0)
        frame(t)
        fig.savefig("door20_kyoto_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door20_kyoto_still.png (t={t}s, {n_all} sites)")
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
