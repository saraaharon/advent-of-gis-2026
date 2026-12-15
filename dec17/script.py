"""
#AdventOfGIS | Door 17: Dendritic Drainage Network | Ganges–Brahmaputra
Same layout as doors 4-16 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Models a hierarchical dendritic drainage network across the Ganges–Brahmaputra
system: tributaries branch and converge into main trunks and delta distributaries,
animated by flow order and upstream-to-downstream propagation.

Usage:
  python 17.py --still        # preview PNG
  python 17.py --still=11.0   # preview at t = 11.0 s
  python 17.py                # full video (+ audio if found beside the script)

Needs: numpy, matplotlib, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.collections import LineCollection

# ---------------------------------------------------------------- config
DOOR_NUM = 17
PLACE = "Ganges–Brahmaputra"
WHAT = "Hierarchical dendritic stream network"
AUDIO = "Song_of_India.mp3"
AUDIO_START = 0.0
OUT = f"door{DOOR_NUM:02d}_ganges_brahmaputra.mp4"

W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5
INTRO = True
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL, GOLD = "#ff2e97", "#00e5ff", "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "dendritic_flow", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"]
)


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- network
def _branch_points(p_start, p_end, bends=5, sway=4.5, rng=None):
    """Creates a natural slightly meandering polyline between two junction points."""
    if rng is None:
        rng = np.random.default_rng(17)
    t_vals = np.linspace(0.0, 1.0, bends + 1)
    base = p_start[None, :] + t_vals[:, None] * (p_end - p_start)[None, :]
    vec = p_end - p_start
    length = max(float(np.hypot(vec[0], vec[1])), 1e-6)
    perp = np.array([-vec[1], vec[0]]) / length
    envelope = np.sin(np.pi * t_vals)
    offsets = rng.normal(0.0, sway, size=bends + 1) * envelope
    offsets[0] = 0.0
    offsets[-1] = 0.0
    pts = base + offsets[:, None] * perp[None, :]
    return pts


def build_dendritic_network(seed=17):
    """
    Builds a coupled Ganges (west) + Brahmaputra (east/northeast) dendritic basin network
    converging toward the Bengal delta/mouth in the south.
    Returns segments (M, 2, 2), orders (M,), flow_progress (M,), and key confluence anchor.
    """
    rng = np.random.default_rng(seed)
    segments = []
    orders = []
    flow_prog = []

    def add_curved_reach(p0, p1, order, prog_start, prog_end, bends=6, sway=3.8):
        pts = _branch_points(np.asarray(p0, dtype=float), np.asarray(p1, dtype=float), bends=bends, sway=sway, rng=rng)
        n_sub = len(pts) - 1
        for i in range(n_sub):
            a, b = pts[i], pts[i + 1]
            segments.append([a, b])
            orders.append(order)
            u0 = prog_start + (prog_end - prog_start) * (i / n_sub)
            u1 = prog_start + (prog_end - prog_start) * ((i + 1) / n_sub)
            flow_prog.append(0.5 * (u0 + u1))

    # Main trunk junctions (x in [0..220], y in [0..140], south = lower y)
    ganges_head = np.array([22.0, 118.0])
    ganges_mid1 = np.array([58.0, 96.0])
    ganges_mid2 = np.array([96.0, 74.0])
    confluence = np.array([134.0, 56.0])

    brahma_head = np.array([202.0, 124.0])
    brahma_bend = np.array([178.0, 96.0])
    brahma_mid = np.array([154.0, 74.0])

    delta_split = np.array([144.0, 36.0])
    mouth_w = np.array([126.0, 10.0])
    mouth_c = np.array([145.0, 6.0])
    mouth_e = np.array([168.0, 12.0])

    # Order 4: Main trunks & lower delta channels
    add_curved_reach(ganges_head, ganges_mid1, 4, 0.25, 0.42, bends=7, sway=4.0)
    add_curved_reach(ganges_mid1, ganges_mid2, 4, 0.42, 0.58, bends=7, sway=3.8)
    add_curved_reach(ganges_mid2, confluence, 4, 0.58, 0.72, bends=6, sway=3.2)

    add_curved_reach(brahma_head, brahma_bend, 4, 0.22, 0.44, bends=7, sway=4.2)
    add_curved_reach(brahma_bend, brahma_mid, 4, 0.44, 0.58, bends=6, sway=3.6)
    add_curved_reach(brahma_mid, confluence, 4, 0.58, 0.72, bends=6, sway=3.0)

    add_curved_reach(confluence, delta_split, 4, 0.72, 0.85, bends=5, sway=2.5)
    add_curved_reach(delta_split, mouth_w, 3, 0.85, 1.00, bends=5, sway=3.0)
    add_curved_reach(delta_split, mouth_c, 4, 0.85, 1.00, bends=5, sway=2.2)
    add_curved_reach(delta_split, mouth_e, 3, 0.85, 1.00, bends=5, sway=3.2)

    # Order 3: Major tributaries feeding Ganges & Brahmaputra
    maj_tribs = [
        ([12.0, 92.0], ganges_mid1, 0.16, 0.42),
        ([38.0, 126.0], ganges_mid1, 0.14, 0.42),
        ([74.0, 118.0], ganges_mid2, 0.18, 0.58),
        ([82.0, 52.0], ganges_mid2, 0.24, 0.58),
        ([112.0, 98.0], confluence, 0.22, 0.72),
        ([118.0, 34.0], confluence, 0.30, 0.72),
        ([212.0, 98.0], brahma_bend, 0.18, 0.44),
        ([194.0, 74.0], brahma_mid, 0.24, 0.58),
        ([174.0, 52.0], brahma_mid, 0.28, 0.58),
    ]
    for p_src, p_dst, ps, pe in maj_tribs:
        add_curved_reach(p_src, p_dst, 3, ps, pe, bends=5, sway=3.2)

    # Order 2 & Order 1: Dendritic sub-tributaries branching off major nodes
    major_nodes = [
        ganges_head, ganges_mid1, ganges_mid2, confluence,
        brahma_head, brahma_bend, brahma_mid, delta_split,
        np.array([38.0, 126.0]), np.array([74.0, 118.0]),
        np.array([112.0, 98.0]), np.array([212.0, 98.0]), np.array([194.0, 74.0]),
    ]
    for node in major_nodes:
        n_branches = int(rng.integers(4, 8))
        for _ in range(n_branches):
            ang = rng.uniform(0.35 * np.pi, 1.15 * np.pi) if node[0] < 130 else rng.uniform(-0.15 * np.pi, 0.65 * np.pi)
            dist = rng.uniform(14.0, 32.0)
            src2 = node + np.array([dist * np.cos(ang), dist * np.sin(ang)])
            src2[0] = np.clip(src2[0], 4.0, 216.0)
            src2[1] = np.clip(src2[1], 16.0, 134.0)
            add_curved_reach(src2, node, 2, 0.08, 0.55, bends=4, sway=2.2)

            # Order 1 fine headwater twigs off each Order 2 branch
            mid_pt = 0.55 * src2 + 0.45 * node
            for _ in range(int(rng.integers(2, 4))):
                ang1 = ang + rng.uniform(-0.65, 0.65)
                d1 = rng.uniform(8.0, 18.0)
                twig_src = mid_pt + np.array([d1 * np.cos(ang1), d1 * np.sin(ang1)])
                twig_src[0] = np.clip(twig_src[0], 3.0, 217.0)
                twig_src[1] = np.clip(twig_src[1], 14.0, 136.0)
                add_curved_reach(twig_src, mid_pt, 1, 0.0, 0.45, bends=3, sway=1.4)

    return (
        np.asarray(segments, dtype=float),
        np.asarray(orders, dtype=int),
        np.asarray(flow_prog, dtype=float),
        confluence,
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
    segments, orders, flow_prog, anchor = build_dendritic_network(seed=17)

    n_all = len(segments)
    mids = 0.5 * (segments[:, 0, :] + segments[:, 1, :])

    x0, y0, x1, y1 = 0.0, 0.0, 220.0, 140.0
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

    ping_dist = np.hypot(mids[:, 0] - anchor[0], mids[:, 1] - anchor[1])
    rmax = max(np.hypot(cx - anchor[0], cy - anchor[1]) for cx in (x0, x1) for cy in (y0, y1))

    # Color by stream order (1..4 -> cyan -> violet -> pink -> gold)
    norm_ord = np.clip((orders - 1.0) / 3.0, 0.0, 1.0)
    ord_rgb = CMAP(norm_ord)[:, :3]
    base_rgb = np.array(to_rgb("#a6b4e8"))
    pink_rgb = np.array(to_rgb(PINK))

    # Line widths scaled by stream order
    lw_arr = 0.85 + 0.75 * (orders - 1.0)

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_FLOW0, T_FLOW1 = R + 0.3, R + 11.5
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG)
    ax.axis("off")

    # Subtle basin backdrop
    basin_bg = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#0c0920", alpha=0.45, zorder=0)
    ax.add_patch(basin_bg)

    lc_glow = LineCollection(
        segments,
        colors=np.zeros((n_all, 4)),
        linewidths=lw_arr * 3.4,
        zorder=2,
    )
    lc_main = LineCollection(
        segments,
        colors=np.zeros((n_all, 4)),
        linewidths=lw_arr,
        zorder=3,
    )
    ax.add_collection(lc_glow)
    ax.add_collection(lc_main)

    # Junction / node markers
    sc = ax.scatter(
        mids[:, 0], mids[:, 1],
        s=np.full(n_all, 6.0, dtype=float),
        c=np.zeros((n_all, 4)),
        linewidths=0,
        zorder=4,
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
    (pk_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    pk_dot = ax.scatter([anchor[0]], [anchor[1]], s=28, c="#ffffff", alpha=0, zorder=9)
    pk_txt = ax.annotate(
        "Ganges–Brahmaputra confluence",
        tuple(anchor),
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
        0.06, 0.93, f"Dendritic Drainage · {PLACE}",
        color="white", size=21, weight="bold", alpha=0,
    )
    sub = fig.text(
        0.06, 0.895, "Tributary convergence & flow hierarchy across the basin",
        color=PINK, size=14, alpha=0,
    )
    hint = fig.text(0.06, 0.855, f"Ping  →  {PLACE} Basin", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, f"DOOR {DOOR_NUM} / 24", color=TXT, size=11, ha="right")
    fig.text(
        0.06, 0.04,
        f"#AdventOfGIS | Door {DOOR_NUM}: Dendritic Drainage Network | {AUTHOR}",
        color=TXT, size=8,
    )
    fig.text(
        0.06, 0.022,
        f"Data: {PLACE} ({WHAT})  |  Music: Nikolai Rimsky-Korsakov, Song of India (Sadko)",
        color=TXT, size=8,
    )

    ly = 0.087
    fig.text(0.06, ly, "Stream order", color=TXT, size=11, va="center")
    fig.text(0.228, ly, "1st", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.236, ly - 0.007, 0.15, 0.014])
    lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.395, ly, "4th+", color=TXT, size=11, va="center")
    fig.text(0.455, ly, "·  headwaters → delta", color=TXT, size=11, va="center")

    veil = plt.Rectangle(
        (0, 0), 1, 1, transform=fig.transFigure,
        facecolor=BG, edgecolor="none", alpha=0, zorder=1000,
    )
    fig.add_artist(veil)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t))
        sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs_c, ys_c = anchor[0] + rr * np.cos(th), anchor[1] + rr * np.sin(th)
                l.set_data(xs_c, ys_c); l.set_alpha(0.95 * a)
                g.set_data(xs_c, ys_c); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        reveal = ss(0, 1, (r - ping_dist) / (0.06 * rmax))
        front = np.exp(-(((r - ping_dist) / (0.03 * rmax)) ** 2)) if R else np.zeros(n_all)

        flow_p = ss(T_FLOW0, T_FLOW1, t)
        active_flow = np.clip((flow_p - flow_prog) / 0.14, 0.0, 1.0)
        w_ord = ss(T_FLOW0 + 1.0, T_FLOW1, t)

        col_base = base_rgb[None, :] * (1.0 - w_ord) + ord_rgb * w_ord
        col = col_base * (1.0 - front[:, None]) + pink_rgb[None, :] * front[:, None]

        main_a = np.clip(reveal * (0.20 + 0.75 * active_flow) + 0.45 * front * reveal, 0, 1)
        glow_a = np.clip(reveal * (0.05 + 0.22 * active_flow * (0.85 + 0.15 * beat)), 0, 1)

        lc_main.set_colors(np.c_[col, main_a])
        lc_glow.set_colors(np.c_[col, glow_a])

        n_rev = int(reveal.sum()) if (R and t < R + 1.5) else n_all
        counter.set_text(f"{n_rev:,} reaches")

        if t >= T_FLOW0:
            bw_txt.set_text(f"Basin flow wave · {flow_p * 100:3.0f}% downstream")
            bw_txt.set_alpha(ss(T_FLOW0, T_FLOW0 + 0.8, t))

        pa_ = ss(T_FLOW0 + 2.0, T_FLOW0 + 3.5, t)
        rp = rad0 * (1 + 0.55 * beat)
        pk_ring.set_data(anchor[0] + rp * np.cos(th), anchor[1] + rp * np.sin(th))
        pk_ring.set_alpha(pa_ * (0.5 + 0.5 * beat))
        pk_dot.set_alpha(pa_)
        pk_txt.set_alpha(pa_)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_FLOW0 + 0.55 * (T_FLOW1 - T_FLOW0)
        frame(t)
        fig.savefig("door17_ganges_brahmaputra_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door17_ganges_brahmaputra_still.png (t={t}s, {n_all:,} reaches)")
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
