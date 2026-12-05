"""
#AdventOfGIS | Door 5: Origin-Destination Flow Arcs | Istanbul (Bosphorus)
Music: Turkish March (Beethoven, The Ruins of Athens).

Same layout as door 4 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).
Intro: a gold arc from Venice (door 4) flies in to the Bosphorus.
Then every origin-destination arc between the Black Sea and the Mediterranean is drawn,
all squeezed through the same strait, with ships travelling along the arcs on the march beat.

Flows:
  * data/bosphorus_od.csv  ->  real OD pairs (columns below)
  * no file                ->  ILLUSTRATIVE gravity-model flows (footer says so!)

CSV columns: origin_lon, origin_lat, dest_lon, dest_lat, n   (optional: origin, dest = port names)

Usage:
  python door05_bosphorus_flow_arcs.py --still        # preview PNG
  python door05_bosphorus_flow_arcs.py --still=2.0    # preview at t = 2.0 s (Venice arc)
  python door05_bosphorus_flow_arcs.py                # full video (+ audio if found)
  python door05_bosphorus_flow_arcs.py --demo         # skip the basemap download

Needs: geopandas, pandas, pyproj, matplotlib, numpy, ffmpeg.
"""
import os, sys, subprocess, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pyproj import Transformer

# ---------------------------------------------------------------- config
OD_FILE = "data/bosphorus_od.csv"
LAND_ZIP = "data/ne_50m_land.zip"
LAND_URLS = ["https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip",
             "https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/50m/physical/ne_50m_land.zip"]
AUDIO = "audio/turkish_march.mp3"
AUDIO_START = 0.0
OUT = "door05_bosphorus_flow_arcs.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.0              # seconds per 2/4 bar of the march -> tune to the recording
VENICE_INTRO = True    # gold Venice -> Istanbul arc at the start
AUTHOR = "Sara AHARON"

PROJ = "+proj=laea +lat_0=40.5 +lon_0=31 +datum=WGS84 +units=m +no_defs"
EXTENT = (21.5, 34.0, 42.5, 47.0)          # lon/lat window: Black Sea -> E. Med
GATE_N = (29.08, 41.22)                    # Black Sea mouth of the Bosphorus
GATE_S = (28.98, 41.00)                    # Marmara end
VENICE = (12.33, 45.44)

BG = "#0a0618"
LAND_FC, LAND_EC = "#120b2b", "#2b2266"
C_S, C_N, C_V = "#00e5ff", "#ff2e97", "#ffd166"   # southbound, northbound, Venice
D_S, D_N = "#b8f8ff", "#ffc2e0"                   # ship dots
TXT = "#8a93b0"


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- flows
# name, lon, lat, weight (illustrative only)
BLACK = [("Constanța", 28.65, 44.17, 8), ("Novorossiysk", 37.77, 44.72, 9),
         ("Odesa", 30.74, 46.48, 6), ("Varna", 27.93, 43.20, 3),
         ("Burgas", 27.47, 42.49, 2.5), ("Samsun", 36.34, 41.29, 3),
         ("Batumi", 41.64, 41.65, 2.5), ("Poti", 41.67, 42.15, 2),
         ("Tuapse", 39.07, 44.10, 3), ("Ereğli", 31.42, 41.28, 3)]
SOUTH = [("Piraeus", 23.64, 37.94, 8), ("Ambarlı", 28.69, 40.97, 7),
         ("Dilovası", 29.52, 40.76, 4), ("Aliağa", 26.97, 38.80, 5),
         ("İzmir", 27.14, 38.44, 4), ("Mersin", 34.64, 36.80, 6),
         ("İskenderun", 36.17, 36.59, 3.5), ("Thessaloniki", 22.93, 40.63, 3),
         ("Tekirdağ", 27.51, 40.97, 2.5), ("Limassol", 33.03, 34.67, 2)]


def is_black_sea(lon, lat):
    return lat > 41.25 or (lon > 31 and lat > 40.9)


def illustrative_flows():
    rng = np.random.default_rng(5)
    fl = []
    for bn, bx, by, bw in BLACK:
        for sn, sx, sy, sw in SOUTH:
            n = bw * sw * rng.lognormal(0, 0.35)
            fl.append(dict(o=bn, ox=bx, oy=by, d=sn, dx=sx, dy=sy, n=n, dir="S"))
            fl.append(dict(o=sn, ox=sx, oy=sy, d=bn, dx=bx, dy=by,
                           n=bw * sw * rng.lognormal(0, 0.35) * 0.8, dir="N"))
    fl.sort(key=lambda f: -f["n"])
    return fl[:90], True


def load_flows():
    if not os.path.exists(OD_FILE):
        print("[!] no OD file - using ILLUSTRATIVE flows (not real traffic)")
        return illustrative_flows()
    import pandas as pd
    df = pd.read_csv(OD_FILE)
    if "n" not in df:
        df["n"] = 1
    for c in ("origin", "dest"):
        if c not in df:
            df[c] = ""
    key = ["origin_lon", "origin_lat", "dest_lon", "dest_lat"]
    df = df.groupby(key + ["origin", "dest"], as_index=False)["n"].sum()
    fl = []
    for r in df.itertuples():
        if is_black_sea(r.origin_lon, r.origin_lat) and not is_black_sea(r.dest_lon, r.dest_lat):
            d = "S"
        elif is_black_sea(r.dest_lon, r.dest_lat) and not is_black_sea(r.origin_lon, r.origin_lat):
            d = "N"
        else:
            continue                                   # doesn't transit the strait
        fl.append(dict(o=r.origin, ox=r.origin_lon, oy=r.origin_lat,
                       d=r.dest, dx=r.dest_lon, dy=r.dest_lat, n=float(r.n), dir=d))
    fl.sort(key=lambda f: -f["n"])
    return fl[:150], False


# ---------------------------------------------------------------- geometry
def qbez(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def arc(a, b, bow, n):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    c = (a + b) / 2 + np.array([-d[1], d[0]]) * bow
    return qbez(a, c, b, n)


def flow_path(o, d, g1, g2, bow=0.2):
    p = np.vstack([arc(o, g1, bow, 70), arc(g1, g2, 0, 12)[1:], arc(g2, d, bow, 70)[1:]])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return p, seg / seg[-1]


def get_land(tf):
    if not os.path.exists(LAND_ZIP):
        os.makedirs("data", exist_ok=True)
        for u in LAND_URLS:
            try:
                urllib.request.urlretrieve(u, LAND_ZIP)
                break
            except Exception as e:
                print(f"[!] basemap download failed ({u}): {e}")
    if not os.path.exists(LAND_ZIP):
        return None
    import geopandas as gpd
    from shapely.geometry import box
    g = gpd.read_file(LAND_ZIP)
    g = gpd.clip(g, box(EXTENT[0] - 6, EXTENT[1] - 4, EXTENT[2] + 6, EXTENT[3] + 4))
    return g.to_crs(PROJ)


# ---------------------------------------------------------------- render
def main():
    demo = "--demo" in sys.argv
    flows, illustrative = load_flows()
    tf = Transformer.from_crs(4326, PROJ, always_xy=True)
    P = lambda lon, lat: np.array(tf.transform(lon, lat))

    # map window (fit the axes aspect)
    lon0, lat0, lon1, lat1 = EXTENT
    gx = np.linspace(lon0, lon1, 12); gy = np.linspace(lat0, lat1, 12)
    pts = np.array([P(x, y) for x in gx for y in gy])
    x0, y0 = pts.min(axis=0); x1, y1 = pts.max(axis=0)
    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        x0 -= (h * ar - w) / 2; x1 += (h * ar - w) / 2
    else:
        y0 -= (w / ar - h) / 2; y1 += (w / ar - h) / 2

    gN, gS = P(*GATE_N), P(*GATE_S)
    gate = (gN + gS) / 2

    R = 3.0 if VENICE_INTRO else 0.0
    T_TITLE = 0.8
    T_B0, T_B1 = 1.5 + R, 10.0 + R
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2
    TRAV = 4 * BAR                                       # seconds for a ship to cross an arc

    # per-flow data
    nmax = max(f["n"] for f in flows)
    for i, f in enumerate(flows):
        o, d = P(f["ox"], f["oy"]), P(f["dx"], f["dy"])
        g1, g2 = (gN, gS) if f["dir"] == "S" else (gS, gN)
        f["xy"], f["cum"] = flow_path(o, d, g1, g2)
        f["lw"] = 0.7 + 2.3 * np.sqrt(f["n"] / nmax)
        f["start"] = T_B0 + (T_B1 - T_B0 - 1.6) * (i / max(1, len(flows) - 1)) ** 0.8
        f["nd"] = 2 + int(7 * np.sqrt(f["n"] / nmax))
        f["off"] = (np.arange(f["nd"]) / f["nd"] + (i * 0.37) % 1) % 1
        f["o_xy"], f["d_xy"] = o, d

    # figure
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG); ax.axis("off")
    land = None if demo else get_land(tf)
    if land is not None:
        land.plot(ax=ax, facecolor=LAND_FC, edgecolor=LAND_EC, linewidth=0.6)
    ax.set_aspect("equal"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    glows, lines = [], []
    for f in flows:
        c = C_S if f["dir"] == "S" else C_N
        (gl,) = ax.plot([], [], color=c, lw=f["lw"] * 3.2, alpha=0, solid_capstyle="round")
        (ln,) = ax.plot([], [], color=c, lw=f["lw"], alpha=0, solid_capstyle="round")
        glows.append(gl); lines.append(ln)

    # port nodes + labels (top ports by volume)
    vol = {}
    for f in flows:
        for nm, xy in ((f["o"], f["o_xy"]), (f["d"], f["d_xy"])):
            k = (nm, round(xy[0]), round(xy[1]))
            vol[k] = vol.get(k, 0) + f["n"]
    node_xy = np.array([[k[1], k[2]] for k in vol])
    node_sz = np.array([8 + 40 * np.sqrt(v / max(vol.values())) for v in vol.values()])
    nodes = ax.scatter(node_xy[:, 0], node_xy[:, 1], s=node_sz, c="#ffffff", alpha=0, zorder=5)
    labels = []
    top = sorted(vol.items(), key=lambda kv: -kv[1])[:12]
    for (nm, x, y), v in top:
        if nm and np.hypot(x - gate[0], y - gate[1]) > 150_000:   # skip labels crowding the strait
            labels.append(ax.annotate(nm, (x, y), xytext=(5, 4), textcoords="offset points",
                                      color=TXT, size=8, alpha=0, zorder=6))

    # ships
    dots = ax.scatter([], [], s=[], zorder=7)
    dcol_f = [(*matplotlib.colors.to_rgb(D_S if f["dir"] == "S" else D_N),) for f in flows]
    dsize = np.concatenate([np.full(f["nd"], 5 + 9 * np.sqrt(f["n"] / nmax)) for f in flows])
    dcol = np.concatenate([np.tile(dcol_f[i], (f["nd"], 1)) for i, f in enumerate(flows)])
    didx = np.concatenate([np.full(f["nd"], i) for i, f in enumerate(flows)])

    # Bosphorus gate ring + label, Venice arc
    (ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    gate_lab = ax.annotate("BOSPHORUS", gate, xytext=(14, -22), textcoords="offset points",
                           color="#ffffff", size=9, weight="bold", alpha=0, zorder=9)
    vstart = None
    if VENICE_INTRO:
        vp = P(*VENICE)
        s = (x0 - vp[0]) / (gate[0] - vp[0])             # where the Venice->gate line hits the left edge
        vstart = np.array([x0, vp[1] + s * (gate[1] - vp[1])])
        varc = arc(vstart, gate, 0.12, 120)
        (vgl,) = ax.plot([], [], color=C_V, lw=9, alpha=0, solid_capstyle="round")
        (vln,) = ax.plot([], [], color="#fff0c0", lw=2.8, alpha=0, solid_capstyle="round")

    title = fig.text(0.06, 0.93, "Origin-Destination Flow Arcs · Bosphorus", color="white",
                     size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Every route squeezes through one strait", color="#ff2e97",
                   size=14, alpha=0)
    hint = fig.text(0.06, 0.855, "Venice  →  Istanbul", color=C_V, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color="#00e5ff", size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 5 / 24", color=TXT, size=11, ha="right")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 5: Origin-Destination Flow Arcs | {AUTHOR}",
             color=TXT, size=8)
    src = "illustrative flows, not real traffic" if illustrative else "AIS-derived origin-destination pairs"
    fig.text(0.06, 0.022, f"Data: {src}  |  Basemap: Natural Earth  |  Music: Beethoven, Turkish March",
             color=TXT, size=8)

    # legend
    ly = 0.087
    fig.text(0.06, ly, "Direction", color=TXT, size=11, va="center")
    for x_line, col, lab, x_txt in ((0.145, C_S, "southbound", 0.178), (0.292, C_N, "northbound", 0.325)):
        fig.add_artist(Line2D([x_line, x_line + 0.027], [ly, ly], transform=fig.transFigure,
                              color=col, lw=3, solid_capstyle="round"))
        fig.text(x_txt, ly, lab, color=TXT, size=11, va="center")
    fig.text(0.445, ly, "·  width = " + ("volume" if illustrative else "ships"), color=TXT, size=11, va="center")

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    theta = np.linspace(0, 2 * np.pi, 60)
    rad0 = (x1 - x0) * 0.012

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2       # march pulse, 1 per bar

        title.set_alpha(ss(0.0, T_TITLE, t)); sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        # Venice -> Istanbul intro
        if VENICE_INTRO:
            k = max(2, int(ss(0.2, R - 0.4, t) * len(varc)))
            a = 1 - ss(R, R + 2.0, t)
            vln.set_data(varc[:k, 0], varc[:k, 1]); vln.set_alpha(a)
            vgl.set_data(varc[:k, 0], varc[:k, 1]); vgl.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        # arcs
        done = 0
        xs, ys = [], []
        for i, f in enumerate(flows):
            p = ss(0, 1, (t - f["start"]) / 1.6)
            k = int(p * len(f["xy"]))
            if k >= 2:
                lines[i].set_data(f["xy"][:k, 0], f["xy"][:k, 1])
                glows[i].set_data(f["xy"][:k, 0], f["xy"][:k, 1])
                lines[i].set_alpha(0.55 + 0.4 * beat)
                glows[i].set_alpha(0.07 + 0.10 * beat)
            if p >= 0.5:
                done += 1
            # ships
            s = (t / TRAV + f["off"]) % 1
            vis = s <= p
            xs.append(np.where(vis, np.interp(s, f["cum"], f["xy"][:, 0]), np.nan))
            ys.append(np.where(vis, np.interp(s, f["cum"], f["xy"][:, 1]), np.nan))
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        ok = ~np.isnan(xs)
        dots.set_offsets(np.c_[np.where(ok, xs, 0), np.where(ok, ys, 0)])
        c = dcol.copy(); a = np.where(ok, 0.95, 0.0)
        dots.set_facecolor(np.c_[c, a]); dots.set_sizes(dsize)
        counter.set_text(f"{done} routes")

        # nodes, labels, gate
        na = ss(T_B0, T_B0 + 3, t)
        nodes.set_alpha(0.85 * na)
        for lb in labels:
            lb.set_alpha(na)
        ga = ss(T_B0 - 0.5, T_B0 + 1.0, t) if not VENICE_INTRO else ss(R - 1.0, R, t)
        r = rad0 * (1 + 0.5 * beat)
        ring.set_data(gate[0] + r * np.cos(theta), gate[1] + r * np.sin(theta))
        ring.set_alpha(ga * (0.5 + 0.5 * beat))
        gate_lab.set_alpha(ga)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else 12.0 + R
        frame(t)
        fig.savefig("door05_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door05_still.png (t={t}s)"); return

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if os.path.exists(AUDIO):
        cmd += ["-ss", str(AUDIO_START), "-i", AUDIO,
                "-af", f"afade=t=in:d=1.0,afade=t=out:st={DUR - 2.5}:d=2.5",
                "-c:a", "aac", "-b:a", "192k"]
    else:
        print(f"[!] no audio at {AUDIO} - video will be silent")
    cmd += ["-t", str(DUR), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(DUR * FPS)
    for i in range(total):
        proc.stdin.write(frame(i / FPS).tobytes())
        if i % 30 == 0:
            print(f"{i}/{total}", end="\r")
    proc.stdin.close(); proc.wait()
    print(f"\nsaved {OUT}  ({DUR:.1f}s)")


if __name__ == "__main__":
    main()
