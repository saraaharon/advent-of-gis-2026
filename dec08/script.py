"""
#AdventOfGIS | Door 8: Kernel Density Hotspot | São Paulo
Music: Overture to O Guarany (Carlos Gomes) - the bandwidth breathes with the bar.

Same layout as doors 4-6 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Intro: the sonar ping from door 7 (Ys) rolls out over São Paulo and lights up every point.
Then a Gaussian kernel grows from a tiny bandwidth to a wide one: the spikes melt into one
surface, and hotspot contours close in around the peak.

Points:
  * data/saopaulo_points.csv  ->  your own points (columns: lon, lat). Edit POINTS_SOURCE.
  * no file                   ->  OpenStreetMap bars, cafes, restaurants (cached in data/)
  * --demo                    ->  fake clusters, no downloads (testing)

Usage:
  python door08_sao_paulo_kernel_density.py --still        # preview PNG (end of the build)
  python door08_sao_paulo_kernel_density.py --still=2.0    # preview at t = 2.0 s (the ping)
  python door08_sao_paulo_kernel_density.py                # full video (+ audio if found)
  python door08_sao_paulo_kernel_density.py --demo         # fake data, no downloads

Needs: numpy, scipy, matplotlib, contourpy, pandas, pyproj, geopandas + osmnx (OSM only), ffmpeg.
"""
import os, sys, time, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.ndimage import gaussian_filter
import contourpy as cp

# ---------------------------------------------------------------- config
POINTS_FILE = "data/saopaulo_points.csv"        # optional: your own lon,lat points
POINTS_SOURCE = "your point data"               # footer text for POINTS_FILE
OSM_CACHE = "data/saopaulo_osm_pois.csv"        # written after the first OSM download
OSM_TAGS = {"amenity": ["bar", "pub", "restaurant", "cafe", "nightclub"]}
WHAT = "bars, cafés, restaurants"
AUDIO = "audio/o_guarany_overture.mp3"          # your CC / public-domain recording
AUDIO_START = 0.0
OUT = "door08_sao_paulo_kernel_density.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 1.5                                       # seconds per bar -> tune to the recording
BBOX = (-46.83, -23.80, -46.36, -23.36)         # lon/lat: São Paulo municipality + core
CRS = 31983                                     # SIRGAS 2000 / UTM 23S
SIG0, SIG1 = 80.0, 500.0                        # kernel bandwidth: start -> end (metres)
LEVELS = (0.15, 0.35, 0.60, 0.85)               # hotspot contours (fraction of the peak)
MAX_DRAW = 25000                                # dots drawn (density always uses every point)
NX = 420                                        # density grid columns
INTRO = True                                    # sonar ping from door 7 at the start
AUTHOR = "Sara AHARON"

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL = "#ff2e97", "#00e5ff"
CMAP = LinearSegmentedColormap.from_list(
    "kde", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"])      # low -> peak
MIRRORS = ["https://overpass.kumi.systems/api",
           "https://overpass.private.coffee/api",
           "https://overpass-api.de/api"]


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def get_osm(bbox, tags):
    import osmnx as ox
    from shapely.geometry import box
    ox.settings.requests_timeout = 180
    for attempt in range(8):
        ox.settings.overpass_url = MIRRORS[attempt % len(MIRRORS)]
        try:
            return ox.features_from_polygon(box(*bbox), tags=tags)
        except Exception as e:
            if type(e).__name__ == "InsufficientResponseError":      # query ran, tile has no matches
                import geopandas as gpd
                return gpd.GeoDataFrame(geometry=[])
            wait = min(10 * 2 ** (attempt // 3), 60)
            print(f"[!] {ox.settings.overpass_url} failed ({type(e).__name__}), retry in {wait}s")
            time.sleep(wait)
    return None


def fetch_osm_points(nt=3):
    """Download in nt x nt tiles (the whole city in one query tends to time out)."""
    import pandas as pd
    import geopandas as gpd
    xs = np.linspace(BBOX[0], BBOX[2], nt + 1)
    ys = np.linspace(BBOX[1], BBOX[3], nt + 1)
    parts, failed = [], 0
    for i in range(nt):
        for j in range(nt):
            print(f"OSM tile {i * nt + j + 1}/{nt * nt}", end=" ... ")
            g = get_osm((xs[i], ys[j], xs[i + 1], ys[j + 1]), OSM_TAGS)
            if g is None:
                failed += 1
                print("FAILED")
            elif len(g) == 0:
                print("empty (no matches)")
            else:
                parts.append(g[["geometry"]])
                print(f"{len(g):,} features")
            time.sleep(2)                                  # be gentle with Overpass
    if not parts:
        return None, failed
    g = pd.concat(parts)
    g = g[~g.index.duplicated()]
    ll = g.to_crs(CRS).centroid.to_crs(4326)
    return pd.DataFrame({"lon": ll.x.values, "lat": ll.y.values}), failed


def load_points(demo=False):
    """(N x 2 array in metres, source string)."""
    if demo:
        rng = np.random.default_rng(8)
        clusters = [(26000, 20000, 1500, 9000), (23000, 17500, 2600, 5000),
                    (30500, 22500, 2200, 4000), (14000, 12500, 3500, 3000),
                    (35000, 11000, 3800, 3000), (20000, 30000, 3000, 2500)]
        pts = [rng.normal([cx, cy], s, size=(n, 2)) for cx, cy, s, n in clusters]
        t = rng.uniform(0, 1, 4500)                                    # one long avenue
        pts.append(np.c_[10000 + 26000 * t, 9000 + 14000 * t ** 1.3] + rng.normal(0, 450, (4500, 2)))
        pts.append(rng.uniform([2000, 2000], [46000, 36000], size=(6000, 2)))
        return np.vstack(pts), "demo data"

    import pandas as pd
    from pyproj import Transformer
    if os.path.exists(POINTS_FILE):
        df, src = pd.read_csv(POINTS_FILE), POINTS_SOURCE
    else:
        if os.path.exists(OSM_CACHE):
            df = pd.read_csv(OSM_CACHE)
        else:
            df, failed = fetch_osm_points()
            if df is None:
                sys.exit("Overpass is down. Try later, or put your own points in "
                         f"{POINTS_FILE} (columns lon, lat).")
            if failed:
                print(f"[!] {failed} tile(s) FAILED - not cached, run again later for the full city")
            else:
                os.makedirs("data", exist_ok=True)
                df.to_csv(OSM_CACHE, index=False)
        src = f"© OpenStreetMap contributors ({WHAT})"
    df = df[df.lon.between(BBOX[0], BBOX[2]) & df.lat.between(BBOX[1], BBOX[3])]
    x, y = Transformer.from_crs(4326, CRS, always_xy=True).transform(df.lon.values, df.lat.values)
    return np.c_[x, y], src


# ---------------------------------------------------------------- render
def main():
    demo = "--demo" in sys.argv
    pts, source = load_points(demo)

    # map window fitted to the axes aspect
    lo, hi = np.percentile(pts, 0.3, axis=0), np.percentile(pts, 99.7, axis=0)
    pad = 0.04 * (hi - lo)
    x0, y0 = lo - pad; x1, y1 = hi + pad
    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2; x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2; y0 -= d; y1 += d
    pts = pts[(pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
    n_all = len(pts)

    # density grid (square cells)
    cell = (x1 - x0) / NX
    NY = int(round((y1 - y0) / cell)); y1 = y0 + NY * cell
    counts = np.histogram2d(pts[:, 1], pts[:, 0], bins=[NY, NX],
                            range=[[y0, y1], [x0, x1]])[0].astype(float)
    cell_km2 = (cell / 1000.0) ** 2
    xc = x0 + (np.arange(NX) + 0.5) * cell
    yc = y0 + (np.arange(NY) + 0.5) * cell

    def dens(sig_m):                                  # Gaussian KDE, points per km2
        return gaussian_filter(counts, sig_m / cell, mode="constant") / cell_km2

    d_final = dens(SIG1)
    dmax_final = float(d_final.max())
    j, i = np.unravel_index(d_final.argmax(), d_final.shape)
    peak = np.array([xc[i], yc[j]])

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_K0, T_K1 = R + 0.8, R + 10.5                    # kernel grows
    T_C = T_K1 - 2.5                                  # contours + peak marker appear
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    # points
    rng = np.random.default_rng(1)
    idx = rng.choice(n_all, min(MAX_DRAW, n_all), replace=False)
    dist_all = np.hypot(pts[:, 0] - peak[0], pts[:, 1] - peak[1])
    dist_s = dist_all[idx]
    rmax = max(np.hypot(cx - peak[0], cy - peak[1]) for cx in (x0, x1) for cy in (y0, y1))
    base_c, pink_c = np.array(to_rgb("#c9d1ff")), np.array(to_rgb(PINK))

    # figure
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG); ax.axis("off")
    im = ax.imshow(np.zeros((NY, NX, 4)), extent=(x0, x1, y0, y1), origin="lower",
                   interpolation="bilinear", zorder=2)
    sc = ax.scatter(pts[idx, 0], pts[idx, 1], s=2.4, c=np.zeros((len(idx), 4)),
                    linewidths=0, zorder=3)
    ax.set_aspect("equal"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    cont = []
    for f in LEVELS:
        lc = LineCollection([], colors=["#fff0c0"], linewidths=1.0, alpha=0, zorder=5)
        ax.add_collection(lc); cont.append(lc)

    th = np.linspace(0, 2 * np.pi, 240)
    rings = []                                        # (glow, line, delay, colour)
    for delay, col in ((0.0, PINK), (0.5, TEAL)):
        (g,) = ax.plot([], [], color=col, lw=9, alpha=0, zorder=4)
        (l,) = ax.plot([], [], color=col, lw=2.2, alpha=0, zorder=4)
        rings.append((g, l, delay))

    rad0 = (x1 - x0) * 0.012
    (pk_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    pk_dot = ax.scatter([peak[0]], [peak[1]], s=22, c="#ffffff", alpha=0, zorder=9)
    right = peak[0] > (x0 + x1) / 2
    pk_txt = ax.annotate(f"peak  {dmax_final:,.0f} / km²", tuple(peak),
                         xytext=(-12 if right else 12, 10), textcoords="offset points",
                         ha="right" if right else "left", color="#ffffff", size=9,
                         weight="bold", alpha=0, zorder=9)

    title = fig.text(0.06, 0.93, "Kernel Density Hotspot · São Paulo", color="white",
                     size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Every dot smoothed into one surface", color=PINK,
                   size=14, alpha=0)
    hint = fig.text(0.06, 0.855, "Ys  →  São Paulo", color=TEAL, size=13, alpha=0)
    bw_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 8 / 24", color=TXT, size=11, ha="right")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 8: Kernel Density Hotspot | {AUTHOR}",
             color=TXT, size=8)
    fig.text(0.06, 0.022, f"Data: {source}  |  Music: Gomes, Overture to O Guarany",
             color=TXT, size=8)

    # legend: "Density  low [gradient] high  ·  peak N points/km²"
    ly = 0.087
    fig.text(0.06, ly, "Density", color=TXT, size=11, va="center")
    fig.text(0.205, ly, "low", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.213, ly - 0.007, 0.15, 0.014]); lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.372, ly, "high", color=TXT, size=11, va="center")
    fig.text(0.445, ly, f"·  peak {dmax_final:,.0f} points / km²", color=TXT, size=11, va="center")

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t)); sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        # ping from door 7: rings expand from the peak, dots light up as the front passes
        r = rmax * ss(0.3, R + 0.3, t) if R else 2 * rmax
        if R:
            for g, l, delay in rings:
                rr = rmax * ss(0.3 + delay, R + 0.3 + delay, t)
                a = ss(0.3, 0.9, t) * (1 - ss(R - 0.3 + delay, R + 0.5 + delay, t))
                xs, ys = peak[0] + rr * np.cos(th), peak[1] + rr * np.sin(th)
                l.set_data(xs, ys); l.set_alpha(0.95 * a)
                g.set_data(xs, ys); g.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))
        band = 0.05 * rmax
        reveal = ss(0, 1, (r - dist_s) / band)
        front = np.exp(-(((r - dist_s) / (0.03 * rmax)) ** 2)) if R else np.zeros(len(idx))
        pa = 0.85 - 0.75 * ss(T_K0 + 1.0, T_K1 - 1.5, t)         # dots fade as the surface forms
        col = base_c[None, :] * (1 - front[:, None]) + pink_c[None, :] * front[:, None]
        a = np.clip(reveal * pa + 0.5 * front * reveal, 0, 1)
        sc.set_facecolors(np.c_[col, a])
        n_rev = int(ss(0, 1, (r - dist_all) / band).sum()) if (R and t < R + 1.5) else n_all
        counter.set_text(f"{n_rev:,} points")

        # kernel: bandwidth grows (log scale), then breathes with the bar
        if t >= T_K0 - 0.1:
            kf = ss(T_K0, T_K1, t)
            breath = 1 + 0.07 * np.sin(2 * np.pi * t / BAR) * ss(T_K1 - 1, T_K1 + 1, t)
            sig = SIG0 * (SIG1 / SIG0) ** kf * breath
            d = dens(sig)
            pk = float(np.percentile(d, 99.9)) or 1.0
            u = np.clip(d / pk, 0, 1) ** 0.55
            rgba = CMAP(u)
            rgba[..., 3] = np.clip(1.6 * u, 0, 1) * ss(T_K0, T_K0 + 1.5, t) * (0.9 + 0.1 * beat)
            im.set_data(rgba)
            bw_txt.set_text(f"Gaussian kernel · bandwidth {sig:,.0f} m")
            bw_txt.set_alpha(ss(T_K0 - 0.3, T_K0 + 0.5, t))

            if t > T_C - 0.2:
                gen = cp.contour_generator(x=xc, y=yc, z=d, line_type=cp.LineType.Separate)
                for k, (lc, f) in enumerate(zip(cont, LEVELS)):
                    segs = [s for s in gen.lines(f * pk) if len(s) > 5]
                    lc.set_segments(segs)
                    lc.set_alpha(float(ss(T_C + 0.5 * k, T_C + 0.5 * k + 1.0, t) * (0.45 + 0.35 * beat)))
                    lc.set_linewidth(0.9 + 0.9 * beat * (k + 1) / len(LEVELS))
        else:
            im.set_data(np.zeros((NY, NX, 4)))

        # peak marker
        pa_ = ss(T_C, T_C + 1.5, t)
        rp = rad0 * (1 + 0.6 * beat)
        pk_ring.set_data(peak[0] + rp * np.cos(th), peak[1] + rp * np.sin(th))
        pk_ring.set_alpha(pa_ * (0.5 + 0.5 * beat))
        pk_dot.set_alpha(pa_); pk_txt.set_alpha(pa_)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_K1 + 1.5
        frame(t)
        fig.savefig("door08_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door08_still.png (t={t}s, {n_all:,} points)"); return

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
