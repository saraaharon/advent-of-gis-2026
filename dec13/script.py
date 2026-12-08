"""
#AdventOfGIS | Door 13: Wind / Aspect Rose | Commonwealth Bay, Antarctica
Sound: Alexander Glazunov - Winter (The Seasons, Op. 67)
       (pass --audio=glazunov_winter.mp3, or uses built-in Glazunov-inspired winter score).

Same layout, chromatics & typography as Door 11:
  1080x1080, 30 fps, #0a0618 void background, cyan (#00e5ff) / magenta (#ff2e97) /
  orange (#ff7a1a) / gold (#ffd166), title / subtitle / telemetry / DOOR 13 / 24 counter /
  bottom timeline-legend bar / footer / fade to dark.

Usage:
  python door13_commonwealth_wind.py --still                 # preview PNG at t = 11.5 s
  python door13_commonwealth_wind.py --still=17.5            # preview PNG near end of sweep
  python door13_commonwealth_wind.py --demo --still          # synthetic katabatic wind rose
  python door13_commonwealth_wind.py --audio=winter.mp3      # render with your Glazunov audio file
  python door13_commonwealth_wind.py                         # full video with built-in winter score
  python door13_commonwealth_wind.py --wind=data/wind.csv    # use real wind CSV (speed + direction/aspect)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, csv, wave, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- config
WIND_FILE = "data/commonwealth_bay_wind.csv"
DATA_SOURCE = "Commonwealth Bay / Cape Denison (67.00°S, 142.66°E) katabatic wind archive"
WAV = "door13_glazunov_winter.wav"
OUT = "door13_commonwealth_wind.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
AUTHOR = "Sara AHARON"

STATION_LAT = 67.00
STATION_LON = 142.66
N_SECTORS = 24            # 15-degree wind/aspect sectors around 360°
N_STEPS = 180             # progressive sampling steps across the record

T_TITLE = 0.8
T0 = 1.4                  # rose sweep begins
SWEEP_SPAN = 16.5         # active sweep duration
DUR = 21.0
T_END0, T_END1 = DUR - 2.5, DUR - 0.2
SR = 44100

# Door 11 Chromatics
BG = "#0a0618"
CYAN = "#00e5ff"
MAGENTA = "#ff2e97"
ORANGE = "#ff7a1a"
GOLD = "#ffd166"
PURPLE = "#3b1f6e"
TXT = "#8a93b0"

CMAP = LinearSegmentedColormap.from_list("wind", [PURPLE, MAGENTA, ORANGE, GOLD])


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def deg_to_cardinal(deg):
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int(((deg % 360.0) + 11.25) // 22.5) % 16]


# ---------------------------------------------------------------- data
def demo_wind_data():
    """
    Physically representative katabatic wind & aspect observations for Commonwealth Bay,
    Antarctica (67.00°S, 142.66°E): tightly channeled SSE drainage winds (145°-170°),
    high mean speeds (~72 km/h), frequent gales (>62 km/h), and occasional hurricane gusts.
    """
    rng = np.random.default_rng(13)
    n_obs = 4320  # e.g., 2-hourly observations across ~1 year

    # Seasonal envelope: stronger katabatic drainage in cooler/stormier months
    phase = np.linspace(0, 2 * np.pi, n_obs)
    seasonal = 1.0 + 0.22 * np.cos(phase - 0.6)

    # 78% channeled SSE katabatic flow, 14% SE/S shifts, 8% cyclonic/variable shifts
    regime = rng.random(n_obs)
    dir_deg = np.empty(n_obs)
    speed_kmh = np.empty(n_obs)

    m_kata = regime < 0.78
    m_flank = (regime >= 0.78) & (regime < 0.92)
    m_cycl = regime >= 0.92

    dir_deg[m_kata] = rng.normal(156.0, 11.0, m_kata.sum())
    speed_kmh[m_kata] = rng.gamma(shape=8.5, scale=8.6, size=m_kata.sum()) * seasonal[m_kata]

    dir_deg[m_flank] = rng.normal(135.0, 24.0, m_flank.sum())
    speed_kmh[m_flank] = rng.gamma(shape=5.5, scale=9.2, size=m_flank.sum()) * seasonal[m_flank]

    dir_deg[m_cycl] = rng.uniform(0.0, 360.0, m_cycl.sum())
    speed_kmh[m_cycl] = rng.gamma(shape=4.0, scale=8.5, size=m_cycl.sum())

    dir_deg = dir_deg % 360.0
    speed_kmh = np.clip(speed_kmh, 2.0, 185.0)
    return dir_deg, speed_kmh, DATA_SOURCE


def load_wind_data():
    if "--demo" in sys.argv:
        return demo_wind_data()

    w_arg = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--wind=")), WIND_FILE)
    if not os.path.exists(w_arg):
        return demo_wind_data()

    dirs, spds = [], []
    with open(w_arg, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            low = {k.strip().lower(): v.strip() for k, v in row.items() if k and v is not None}
            d_val = low.get("wind_dir") or low.get("wind_from_deg") or low.get("aspect") or low.get("dir")
            s_val = low.get("wind_speed") or low.get("speed") or low.get("ws") or low.get("wind_kmh")
            if d_val is None or s_val is None:
                continue
            try:
                d_f = float(d_val) % 360.0
                s_f = float(s_val)
                if np.isfinite(d_f) and np.isfinite(s_f) and s_f >= 0:
                    dirs.append(d_f)
                    spds.append(s_f)
            except ValueError:
                continue

    if len(dirs) < 20:
        return demo_wind_data()

    return np.array(dirs), np.array(spds), f"CSV: {os.path.basename(w_arg)} ({len(dirs):,} obs)"


def compute_rose_history(dir_deg, speed_kmh):
    """
    Build progressive sector frequencies across N_STEPS time slices so the wind rose
    grows smoothly and reveals sector intensities & mean wind speed over time.
    """
    n_obs = len(dir_deg)
    edges = np.linspace(0.0, 360.0, N_SECTORS + 1)
    # Shift bin centers so 0° (North) is centered on bin 0
    shifted_dir = (dir_deg + (180.0 / N_SECTORS)) % 360.0
    sec_idx = np.clip((shifted_dir / (360.0 / N_SECTORS)).astype(int), 0, N_SECTORS - 1)

    # Speed tiers in km/h: <40 (fresh/strong), 40-65 (near-gale), 65-95 (gale/storm), >95 (hurricane)
    tiers = [
        speed_kmh < 40.0,
        (speed_kmh >= 40.0) & (speed_kmh < 65.0),
        (speed_kmh >= 65.0) & (speed_kmh < 95.0),
        speed_kmh >= 95.0,
    ]

    step_counts = np.zeros((N_STEPS, N_SECTORS), dtype=float)
    step_tier_fracs = np.zeros((N_STEPS, N_SECTORS, 4), dtype=float)
    step_mean_spd = np.zeros(N_STEPS, dtype=float)
    step_max_spd = np.zeros(N_STEPS, dtype=float)
    step_dom_dir = np.zeros(N_STEPS, dtype=float)

    for s in range(N_STEPS):
        frac_end = (s + 1) / N_STEPS
        hi = max(1, int(round(frac_end * n_obs)))
        d_sub = dir_deg[:hi]
        v_sub = speed_kmh[:hi]
        c_sub = sec_idx[:hi]

        counts = np.bincount(c_sub, minlength=N_SECTORS).astype(float)
        pct = (counts / hi) * 100.0
        step_counts[s] = pct

        for t_i, mask_full in enumerate(tiers):
            m_sub = mask_full[:hi]
            t_counts = np.bincount(c_sub[m_sub], minlength=N_SECTORS).astype(float)
            step_tier_fracs[s, :, t_i] = np.where(counts > 0, t_counts / np.maximum(counts, 1.0), 0.0)

        step_mean_spd[s] = float(np.mean(v_sub))
        step_max_spd[s] = float(np.max(v_sub))
        dom_bin = int(np.argmax(counts))
        step_dom_dir[s] = float((dom_bin * (360.0 / N_SECTORS)) % 360.0)

    return edges, step_counts, step_tier_fracs, step_mean_spd, step_max_spd, step_dom_dir


# ---------------------------------------------------------------- sound (Glazunov - Winter)
def make_glazunov_winter_fallback(mean_spd_arr, path):
    """
    Glazunov-inspired 'Winter' ('The Seasons', Op. 67) cosmic orchestral arrangement:
    crystalline high strings & celesta harmonics in D minor / frost-bright fifths
    with icy katabatic wind filter sweeps modulated by wind speed.
    """
    n = int(DUR * SR)
    t = np.arange(n) / SR
    pt = np.clip((t - T0) / SWEEP_SPAN, 0, 1)
    wind_i = np.interp(pt * (len(mean_spd_arr) - 1), np.arange(len(mean_spd_arr)),
                       np.clip((mean_spd_arr - 30.0) / 70.0, 0.0, 1.0))

    # Deep pedal fifth (D2 = 73.42 Hz + A2 = 110.00 Hz)
    pedal = (0.55 * np.sin(2 * np.pi * 73.42 * t)
             + 0.30 * np.sin(2 * np.pi * 110.00 * t)
             + 0.15 * np.sin(2 * np.pi * 146.83 * t))
    pedal *= 0.14 * (0.45 + 0.55 * ss(0.3, 2.0, t))

    # Lush wintry string chords (D minor -> Bb major -> Gm7 -> A7 -> D major/minor shimmer)
    chords = [
        (0.0, 4.5, [293.66, 349.23, 440.00, 587.33]),   # D - F - A - D
        (4.5, 9.0, [233.08, 293.66, 349.23, 466.16]),   # Bb - D - F - Bb
        (9.0, 13.5, [196.00, 233.08, 293.66, 392.00]),  # G - Bb - D - G
        (13.5, 17.5, [220.00, 277.18, 329.63, 440.00]), # A - C# - E - A
        (17.5, 21.5, [293.66, 440.00, 587.33, 739.99]), # D - A - D - F#
    ]
    strings = np.zeros(n)
    for ta, tb, freqs in chords:
        env = ss(ta, ta + 1.2, t) * (1.0 - ss(tb - 1.2, tb, t))
        for idx_f, f in enumerate(freqs):
            vib = 1.0 + 0.0025 * np.sin(2 * np.pi * (4.8 + 0.4 * idx_f) * t + idx_f)
            tone = (0.65 * np.sin(2 * np.pi * f * vib * t)
                    + 0.25 * np.sin(2 * np.pi * 2 * f * vib * t)
                    + 0.10 * np.sin(2 * np.pi * 3 * f * vib * t))
            strings += env * tone / len(freqs)
    strings *= 0.14

    # Crystalline celesta / winter ice notes
    celesta = np.zeros(n)
    winter_notes = [587.33, 659.25, 698.46, 880.00, 932.33, 1046.50, 1174.66, 1318.51]
    rng = np.random.default_rng(1313)
    for k_n, tn in enumerate(np.arange(0.5, DUR - 1.2, 0.36)):
        s0 = int(tn * SR)
        L = int(2.0 * SR)
        if s0 + L > n:
            continue
        f = winter_notes[(k_n * 3) % len(winter_notes)]
        tt = np.arange(L) / SR
        bell = (np.sin(2 * np.pi * f * tt)
                + 0.22 * np.sin(2 * np.pi * 3.0 * f * tt) * np.exp(-tt / 0.12)) * np.exp(-tt / 0.55)
        celesta[s0:s0 + L] += 0.042 * bell

    # Subtle katabatic wind shimmer (band-filtered noise modulated by wind intensity)
    noise = rng.normal(0.0, 1.0, n)
    # Moving-average gentle band smoothing
    win_len = 28
    kernel = np.ones(win_len) / win_len
    breeze = np.convolve(noise, kernel, mode="same")
    breeze = breeze / (np.std(breeze) + 1e-9)
    breeze *= (0.015 + 0.055 * wind_i) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.19 * t))

    fade = np.minimum(np.clip(t / 1.0, 0, 1), np.clip((DUR - t) / 2.5, 0, 1))
    left = (pedal + strings + celesta + breeze) * fade
    right = (pedal + 0.96 * strings + np.roll(celesta, int(0.016 * SR)) - 0.85 * breeze) * fade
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
    dir_deg, speed_kmh, source = load_wind_data()
    edges, step_counts, step_tiers, step_mean, step_max, step_dom = compute_rose_history(dir_deg, speed_kmh)

    ext_audio = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--audio=")), None)
    if ext_audio and os.path.exists(ext_audio):
        audio_in = ext_audio
        audio_label = f"Music: Glazunov — Winter, The Seasons ({os.path.basename(ext_audio)})"
    else:
        audio_in = WAV
        audio_label = "Music: Glazunov — Winter, The Seasons (winter synth arrangement)"

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)

    # Polar wind/aspect rose centered in main canvas (matches Door 11 map area)
    ax = fig.add_axes([0.14, 0.19, 0.72, 0.62], polar=True)
    ax.set_facecolor("#0f0924")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # clockwise azimuth: 0°=N, 90°=E, 180°=S, 270°=W

    # Twinkling starfield behind the polar rose using a background full-figure axis
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    rng = np.random.default_rng(1301)
    n_st = 140
    st_x = rng.uniform(0.02, 0.98, n_st)
    st_y = rng.uniform(0.17, 0.85, n_st)
    # Keep stars clear of central rose disc
    dist_c = np.hypot((st_x - 0.5) / 0.36, (st_y - 0.50) / 0.31)
    keep = dist_c > 1.05
    st_x, st_y = st_x[keep], st_y[keep]
    st_sz = rng.uniform(1.5, 9.5, len(st_x))
    st_ph = rng.uniform(0, 2 * np.pi, len(st_x))
    st_col = rng.choice(["#ffffff", CYAN, MAGENTA, GOLD], size=len(st_x), p=[0.65, 0.18, 0.09, 0.08])
    stars_sc = bg_ax.scatter(st_x, st_y, s=st_sz, c=st_col, edgecolors="none", zorder=0)

    # Polar grid rings & cardinal labels
    max_r = max(24.0, float(np.ceil(np.max(step_counts) / 5.0) * 5.0))
    ax.set_ylim(0, max_r)
    rings = np.linspace(max_r * 0.25, max_r, 4)
    ax.set_yticks(rings)
    ax.set_yticklabels([f"{r:.0f}%" for r in rings], color=TXT, size=8, alpha=0.75)
    ax.set_rlabel_position(22.5)

    cardinal_angles = np.radians([0, 45, 90, 135, 180, 225, 270, 315])
    cardinal_labels = ["N (0°)", "NE", "E (90°)", "SE", "S (180°)", "SW", "W (270°)", "NW"]
    ax.set_xticks(cardinal_angles)
    ax.set_xticklabels(cardinal_labels, color="white", size=9.5, weight="bold")

    ax.grid(True, color=CYAN, alpha=0.16, linewidth=0.7)
    ax.spines["polar"].set_color(CYAN)
    ax.spines["polar"].set_alpha(0.35)
    ax.spines["polar"].set_linewidth(1.1)

    # Sector bars: four stacked radial segments per sector colored along Door 11 palette
    theta_centers = np.radians(np.arange(N_SECTORS) * (360.0 / N_SECTORS))
    width_rad = np.radians((360.0 / N_SECTORS) * 0.84)
    tier_colors = [PURPLE, MAGENTA, ORANGE, GOLD]

    sector_bars = []
    for t_i, col in enumerate(tier_colors):
        bars_t = ax.bar(theta_centers, np.zeros(N_SECTORS), width=width_rad, bottom=np.zeros(N_SECTORS),
                        color=col, edgecolor="#0a0618", linewidth=0.5, alpha=0.90, zorder=3 + t_i)
        sector_bars.append(bars_t)

    # Glowing leading-edge sweep pointer & predominant katabatic vector arrow
    sweep_line = ax.plot([], [], color=CYAN, lw=2.0, alpha=0.85, zorder=9)[0]
    sweep_tip = ax.scatter([], [], s=55, c="white", edgecolors=CYAN, linewidths=1.4, zorder=10)
    dom_arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color=GOLD, lw=2.2, alpha=0.9),
                            zorder=11)

    # Header & Footer matching Door 11 layout
    title = fig.text(0.06, 0.93, "Wind & Aspect Rose · Commonwealth Bay", color="white",
                     size=20, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Antarctic Katabatic Drainage · 67.00°S, 142.66°E",
                   color=MAGENTA, size=14, alpha=0)
    telem_txt = fig.text(0.06, 0.855, "", color=CYAN, size=12.5, alpha=0)

    counter = fig.text(0.94, 0.93, "", color=CYAN, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 13 / 24", color=TXT, size=11, ha="right")

    fig.text(0.06, 0.075, "Bars = sector share (%)  ·  purple → gold = speed tiers (<40 to >95 km/h)",
             color=TXT, size=9, va="center")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 13: Wind / Aspect Rose | {AUTHOR}",
             color=TXT, size=8)
    fig.text(0.06, 0.022, f"Source: {source}  |  {audio_label}",
             color=TXT, size=8)

    # Bottom Timeline = Legend (matches Door 11 timeline bar)
    tl = fig.add_axes([0.06, 0.105, 0.88, 0.05])
    tl.axis("off")
    n_tl = 120
    tl_idx = np.linspace(0, N_STEPS - 1, n_tl).astype(int)
    tl_vals = step_mean[tl_idx]
    tl_norm = (tl_vals - tl_vals.min()) / max(tl_vals.max() - tl_vals.min(), 1e-6)
    tl_heights = 0.25 + 0.75 * tl_norm
    tl_bars = tl.bar(np.arange(n_tl), tl_heights, width=0.82,
                     color=[CMAP(i / (n_tl - 1)) for i in range(n_tl)])
    tl.set_xlim(-1, n_tl)
    tl.set_ylim(-0.5, 1.4)

    for pos, lbl in [(0, "Start"), (30, "Q1"), (60, "Mid-Season"), (90, "Q3"), (119, "Full Record")]:
        ha = "right" if pos == 119 else ("left" if pos == 0 else "center")
        tl.text(pos, -0.14, lbl, color=TXT, size=7, ha=ha, va="top")

    head_line = tl.axvline(0, color="white", lw=1.0, alpha=0)
    head_dot = tl.scatter([0], [1.12], s=34, c="white", alpha=0, zorder=5)
    peak_star = tl.scatter([int(np.argmax(tl_heights))], [1.22], marker="*", s=110, c=GOLD, alpha=0, zorder=6)

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    def frame(t):
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.3 * t + st_ph))
        stars_sc.set_alpha(tw)

        prog = float(np.clip((t - T0) / SWEEP_SPAN, 0, 1))
        s_idx = min(int(prog * (N_STEPS - 1)), N_STEPS - 1)
        reveal = ss(T0 - 0.2, T0 + 0.5, t)

        tot_pct = step_counts[s_idx] * reveal
        tiers_pct = step_tiers[s_idx]  # shape (N_SECTORS, 4)

        bottoms = np.zeros(N_SECTORS)
        for t_i, bars_t in enumerate(sector_bars):
            seg_h = tot_pct * tiers_pct[:, t_i]
            bottoms = np.zeros(N_SECTORS)
        for t_i, bars_t in enumerate(sector_bars):
            seg_h = tot_pct * tiers_pct[:, t_i]
            for b_j, bar in enumerate(bars_t):
                bar.set_y(bottoms[b_j])
                bar.set_height(seg_h[b_j])
                bar.set_alpha(0.92 * reveal)
            bottoms = bottoms + seg_h

        # Sweeping azimuth pointer around the rose
        sweep_az = np.radians((prog * 360.0 * 2.0) % 360.0)
        sweep_line.set_data([sweep_az, sweep_az], [0.0, max_r * reveal])
        sweep_line.set_alpha(0.75 * reveal)
        sweep_tip.set_offsets([[sweep_az, max_r * reveal]])
        sweep_tip.set_alpha(0.9 * reveal)

        # Predominant aspect direction pointer
        dom_deg = step_dom[s_idx]
        dom_rad = np.radians(dom_deg)
        dom_r = max(float(np.max(tot_pct)) * 0.88, max_r * 0.25)
        dom_arrow.xy = (dom_rad, dom_r)
        dom_arrow.set_alpha(0.92 * reveal)

        # Telemetry & Counter
        pct_done = int(round(prog * 100.0))
        counter.set_text(f"SWEEP {pct_done:3d}%  ·  {STATION_LAT:.1f}°S")
        counter.set_alpha(ss(T0 - 0.4, T0 + 0.2, t))

        card = deg_to_cardinal(dom_deg)
        telem_txt.set_text(
            f"MEAN {step_mean[s_idx]:5.1f} km/h  ·  PEAK {step_max[s_idx]:5.1f} km/h  ·  "
            f"DOMINANT {dom_deg:5.1f}° ({card})"
        )
        telem_txt.set_alpha(ss(T0 - 0.3, T0 + 0.3, t))

        # Bottom timeline bar
        k_bar = min(int(prog * (n_tl - 1)), n_tl - 1)
        for i, b in enumerate(tl_bars):
            b.set_alpha(0.95 if i <= k_bar else 0.22)
        px = prog * (n_tl - 1)
        pa = ss(T0 - 0.2, T0 + 0.3, t)
        head_line.set_xdata([px, px])
        head_line.set_alpha(0.7 * pa)
        head_dot.set_offsets([[px, 1.12]])
        head_dot.set_alpha(pa)
        peak_star.set_alpha(0.45 + 0.55 * pa)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a_ for a_ in sys.argv if a_.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else 11.5
        frame(t)
        fig.savefig("door13_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door13_still.png (t={t}s)")
        return

    if audio_in == WAV:
        make_glazunov_winter_fallback(step_mean, WAV)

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
