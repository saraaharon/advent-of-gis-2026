"""
#AdventOfGIS | Door 9: Warped Map Graticule | The Indian Ocean gravity hole
Music: Calm Sea and Prosperous Voyage (Mendelssohn) - the sea breathes with the bar.

Same layout as doors 4-8 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

A flat lat/lon graticule over the Indian Ocean. Then the sea is allowed to follow gravity: every
grid vertex is lifted by the geoid height (EGM96). The grid sinks into the deepest dent on Earth,
about 107 m below the reference ellipsoid, south of India. A little ship sails the voyage across it.

Data (downloaded automatically on the first run, cached in data/):
  * EGM96 15' geoid grid   (NGA, via the OSGeo PROJ-data repository on GitHub)
  * Natural Earth 1:50m coastline (GitHub)

Usage:
  python door09_indian_ocean_gravity_hole.py --still          # preview PNG (ship mid-voyage)
  python door09_indian_ocean_gravity_hole.py --still=5.0      # preview at t = 5.0 s (the sag)
  python door09_indian_ocean_gravity_hole.py                  # full video (+ audio if found)

Needs: numpy, scipy, matplotlib, rasterio, ffmpeg.
"""
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.interpolate import RegularGridInterpolator

# ---------------------------------------------------------------- config
GEOID_FILE = "data/egm96_15.tif"
GEOID_URLS = ["https://raw.githubusercontent.com/OSGeo/PROJ-data/master/us_nga/us_nga_egm96_15.tif",
              "https://cdn.proj.org/us_nga_egm96_15.tif"]
COAST_FILE = "data/ne_50m_coastline.geojson"
COAST_URLS = ["https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_coastline.geojson"]
AUDIO = "audio/calm_sea_mendelssohn.mp3"          # your CC / public-domain recording
AUDIO_START = 0.0
OUT = "door09_indian_ocean_gravity_hole.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 2.4                                         # seconds per bar -> tune to the recording
LON = (35.0, 125.0)
LAT = (-40.0, 40.0)
STEP = 5.0                                        # graticule spacing (degrees)
DENT_DEG = 18.0                                   # map degrees the deepest dent sinks at ex = 1
EL_END = 47.0                                     # final camera elevation (90 = top-down)
AZ_END = 24.0                                     # final camera rotation (degrees)
SHIP_LAT = 4.75                                   # the voyage runs along the parallel of the geoid low
SHIP_LON = (52.0, 92.0)                           # sea only (Somalia -> Sumatra)
AUTHOR = "Sara AHARON"

DUR = 20.0
T_TITLE = 0.8
T_SAG0, T_SAG1 = 2.6, 10.0                        # the sea starts to follow gravity
T_MARK = 8.5                                      # geoid-low marker
T_SHIP0, T_SHIP1 = 9.0, 17.5                      # the voyage
T_END0, T_END1 = DUR - 2.5, DUR - 0.2

BG = "#0a0618"
TXT = "#8a93b0"
PINK, TEAL = "#ff2e97", "#00e5ff"
CMAP = LinearSegmentedColormap.from_list("geoid", ["#ff2e97", "#7b5cff", "#00e5ff"])   # low -> high


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def fetch(path, urls):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for u in urls:
        try:
            print("downloading", u)
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
            return
        except Exception as e:
            print("  failed:", e)
    sys.exit(f"Could not download {path}. Save it manually from:\n  " + "\n  ".join(urls))


def load_geoid():
    import rasterio
    fetch(GEOID_FILE, GEOID_URLS)
    with rasterio.open(GEOID_FILE) as s:
        a = s.read(1).astype("float64")
        t = s.transform                              # pixel centres: lon0 + dx/2 ... (half-pixel shift)
        lon = t.c + t.a * (np.arange(s.width) + 0.5)
        lat = t.f + t.e * (np.arange(s.height) + 0.5)
    a = a[::-1]                                      # latitude ascending
    lat = lat[::-1]
    interp = RegularGridInterpolator((lat, lon), a, method="linear", bounds_error=False, fill_value=None)
    return interp, a, lat, lon


def load_coast(geoid):
    fetch(COAST_FILE, COAST_URLS)
    feats = json.load(open(COAST_FILE, encoding="utf-8"))["features"]
    lines = []
    for f in feats:
        g = f["geometry"]
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        lines += [np.array(p) for p in parts]
    A, B = [], []
    for ln in lines:
        lo, la = ln[:, 0], ln[:, 1]
        ok = (lo >= LON[0] - 1) & (lo <= LON[1] + 1) & (la >= LAT[0] - 1) & (la <= LAT[1] + 1)
        idx = np.where(ok)[0]
        if len(idx) < 2:
            continue
        for k in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(k) < 2:
                continue
            pts = np.c_[lo[k], la[k]]
            n = geoid(np.c_[pts[:, 1], pts[:, 0]])
            p3 = np.c_[pts, n]
            A.append(p3[:-1]); B.append(p3[1:])
    return np.vstack(A), np.vstack(B)


def build_grid(geoid):
    lons = np.arange(LON[0], LON[1] + 1e-6, 0.25)
    lats = np.arange(LAT[0], LAT[1] + 1e-6, 0.25)
    A, B = [], []
    def add(lo, la):
        n = geoid(np.c_[la, lo])
        p3 = np.c_[lo, la, n]
        A.append(p3[:-1]); B.append(p3[1:])
    for x in np.arange(LON[0], LON[1] + 1e-6, STEP):
        add(np.full_like(lats, x), lats)
    for y in np.arange(LAT[0], LAT[1] + 1e-6, STEP):
        add(lons, np.full_like(lons, y))
    return np.vstack(A), np.vstack(B)


# ---------------------------------------------------------------- render
def main():
    geoid, grid, glat, glon = load_geoid()
    sel = np.ix_((glat >= LAT[0]) & (glat <= LAT[1]), (glon >= LON[0]) & (glon <= LON[1]))
    sub = grid[sel]
    sla, slo = glat[(glat >= LAT[0]) & (glat <= LAT[1])], glon[(glon >= LON[0]) & (glon <= LON[1])]
    i, j = np.unravel_index(sub.argmin(), sub.shape)
    n_min, lat_m, lon_m = float(sub.min()), float(sla[i]), float(slo[j])
    n_max = float(sub.max())
    is_global = abs(n_min - float(grid.min())) < 0.5
    print(f"geoid low in view: {n_min:.1f} m at {lat_m:.2f}N {lon_m:.2f}E"
          f"{'  (the lowest geoid on Earth)' if is_global else ''}")
    K = DENT_DEG / abs(n_min)                         # map degrees per metre at ex = 1
    exag = K * 111_000.0                              # apparent vertical exaggeration at ex = 1

    gA, gB = build_grid(geoid)
    cA, cB = load_coast(geoid)
    flatA, flatB = gA.copy(), gB.copy()
    flatA[:, 2] = 0; flatB[:, 2] = 0

    lo_n, hi_n = n_min - 3, n_max + 3
    seg_n = 0.5 * (gA[:, 2] + gB[:, 2])
    col_full = CMAP(np.clip((seg_n - lo_n) / (hi_n - lo_n), 0, 1))
    col_flat = np.tile(np.array([*to_rgb("#6a5cff"), 1.0]), (len(gA), 1))

    az_c, el_c = 0.0, np.radians(90.0)
    cam = {"az": 0.0, "el": np.radians(90.0), "ex": 0.0}
    lon_c, lat_c = 0.5 * sum(LON), 0.5 * sum(LAT)

    def proj(p, ex, az, el):
        x, y, z = p[..., 0] - lon_c, p[..., 1] - lat_c, p[..., 2] * K * ex
        xr = x * np.cos(az) - y * np.sin(az)
        yr = x * np.sin(az) + y * np.cos(az)
        return np.stack([xr, yr * np.sin(el) + z * np.cos(el)], axis=-1)

    def segs(A, B, ex, az, el):
        return np.stack([proj(A, ex, az, el), proj(B, ex, az, el)], axis=1)

    # window: union of the start and end views
    pts = []
    for ex, az, el in ((0.0, 0.0, np.radians(90.0)), (1.15, np.radians(AZ_END), np.radians(EL_END)),
                       (0.0, np.radians(AZ_END), np.radians(EL_END))):
        pts.append(segs(gA, gB, ex, az, el).reshape(-1, 2))
    pts = np.vstack(pts)
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    padx, pady = 0.03 * (x1 - x0), 0.06 * (y1 - y0)
    x0 -= padx; x1 += padx; y0 -= pady; y1 += pady
    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2; x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2; y0 -= d; y1 += d

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG); ax.axis("off")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")

    ghost = LineCollection([], colors=["#c9d1ff"], linewidths=0.6, alpha=0.0, zorder=1)
    glow = LineCollection([], linewidths=4.0, alpha=0.0, zorder=2)
    grid_lc = LineCollection([], linewidths=1.15, zorder=3)
    coast = LineCollection([], colors=["#dfe6ff"], linewidths=0.8, alpha=0.0, zorder=4)
    for c in (ghost, glow, grid_lc, coast):
        ax.add_collection(c)

    th = np.linspace(0, 2 * np.pi, 181)
    ripple = [LineCollection([], colors=[PINK], linewidths=1.6, alpha=0, zorder=5) for _ in range(3)]
    for r in ripple:
        ax.add_collection(r)
    wake = LineCollection([], linewidths=2.2, zorder=7)
    ax.add_collection(wake)
    (ship_glow,) = ax.plot([], [], "o", ms=16, color="#ffffff", alpha=0.0, zorder=7)
    (ship,) = ax.plot([], [], "o", ms=6, color="#ffffff", alpha=0.0, zorder=8)
    (mk_ring,) = ax.plot([], [], color="#ffffff", lw=1.6, alpha=0, zorder=8)
    mk_dot = ax.scatter([], [], s=22, c="#ffffff", alpha=0, zorder=9)
    mk_txt = ax.annotate(f"{n_min:+.0f} m", (0, 0), xytext=(14, -22), textcoords="offset points",
                         color="#ffffff", size=11, weight="bold", alpha=0, zorder=9)
    mk_sub = ax.annotate("lowest geoid on Earth" if is_global else "geoid low", (0, 0), xytext=(14, -36),
                         textcoords="offset points", color=TXT, size=8, alpha=0, zorder=9)

    labels = [("AFRICA", 38.0, -4.0), ("INDIA", 77.0, 22.0), ("AUSTRALIA", 118.0, -27.0)]
    lab_t = [ax.text(0, 0, s, color=TXT, size=8, alpha=0, ha="center", zorder=6) for s, _, _ in labels]
    lab_p = np.array([[lo, la, float(geoid([[la, lo]])[0])] for _, lo, la in labels])

    title = fig.text(0.06, 0.93, "The Indian Ocean Gravity Hole", color="white", size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Warped Map Graticule · the sea follows gravity", color=PINK, size=14, alpha=0)
    hint = fig.text(0.06, 0.855, "The sea is not flat.", color=TEAL, size=13, alpha=0)
    exag_txt = fig.text(0.06, 0.855, "", color=TEAL, size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color=TEAL, size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 9 / 24", color=TXT, size=11, ha="right")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 9: Warped Map Graticule | {AUTHOR}", color=TXT, size=8)
    fig.text(0.06, 0.022, "Data: EGM96 geoid (NGA via PROJ-data), coastline © Natural Earth  |  "
                          "Music: Mendelssohn, Calm Sea and Prosperous Voyage", color=TXT, size=8)

    ly = 0.087
    fig.text(0.06, ly, "Geoid height", color=TXT, size=11, va="center")
    fig.text(0.235, ly, f"{n_min:+.0f} m", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.243, ly - 0.007, 0.15, 0.014]); lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.402, ly, f"{n_max:+.0f} m", color=TXT, size=11, va="center")
    fig.text(0.49, ly, "·  sea level vs. a smooth reference ellipsoid", color=TXT, size=11, va="center")

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG, edgecolor="none",
                         alpha=0, zorder=1000)
    fig.add_artist(veil)

    min_pt = np.array([[lon_m, lat_m, n_min]])

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * t / BAR)) ** 2
        title.set_alpha(ss(0.0, T_TITLE, t)); sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))
        hint.set_alpha(ss(0.5, 1.3, t) * (1 - ss(T_SAG0 + 0.4, T_SAG0 + 1.4, t)))

        tilt = ss(T_SAG0, T_SAG1, t)
        breath = 1 + 0.05 * np.sin(2 * np.pi * t / BAR) * ss(T_SAG1 - 1, T_SAG1 + 1, t)
        ex = ss(T_SAG0 + 0.4, T_SAG1, t) * breath
        el = np.radians(90.0 - (90.0 - EL_END) * tilt)
        az = np.radians(AZ_END * ss(T_SAG0, 15.0, t))

        mix = ss(T_SAG0, T_SAG0 + 3.0, t)
        grid_lc.set_segments(segs(gA, gB, ex, az, el))
        grid_lc.set_color(col_flat * (1 - mix) + col_full * mix)
        grid_lc.set_alpha(0.9 * ss(0.3, 1.2, t))
        glow.set_segments(segs(gA, gB, ex, az, el))
        glow.set_color(col_flat * (1 - mix) + col_full * mix)
        glow.set_alpha(0.12 * ss(0.3, 1.2, t))
        ghost.set_segments(segs(flatA, flatB, ex, az, el))
        ghost.set_alpha(0.16 * ss(T_SAG0 + 0.5, T_SAG0 + 2.5, t))
        coast.set_segments(segs(cA, cB, ex, az, el))
        coast.set_alpha(0.55 * ss(1.0, 2.2, t))
        for tx, p in zip(lab_t, lab_p):
            q = proj(p, ex, az, el)
            tx.set_position((q[0], q[1] + 2.0)); tx.set_alpha(0.8 * ss(2.0, 3.0, t))

        exag_txt.set_text(f"Geoid height · vertical exaggeration ×{exag * ex:,.0f}")
        exag_txt.set_alpha(ss(T_SAG0 + 0.8, T_SAG0 + 1.8, t))

        # gravity ripples spreading from the low (one per two bars)
        for k, r in enumerate(ripple):
            u = ((t - T_MARK - k * BAR * 2 / 3) / (BAR * 2)) % 1.0 if t > T_MARK else 2.0
            if u > 1:
                r.set_alpha(0); continue
            rad = 2 + 22 * u
            lo = lon_m + rad * np.cos(th); la = lat_m + rad * np.sin(th)
            n = geoid(np.c_[la, lo])
            q = proj(np.c_[lo, la, n], ex, az, el)
            r.set_segments([np.stack([q[:-1], q[1:]], axis=1).reshape(-1, 2, 2)][0])
            r.set_alpha(0.55 * (1 - u) * ss(T_MARK, T_MARK + 1.0, t))

        # geoid-low marker
        q = proj(min_pt, ex, az, el)[0]
        pa = ss(T_MARK, T_MARK + 1.5, t)
        rr = 1.2 * (1 + 0.6 * beat)
        ring = proj(np.c_[lon_m + rr * np.cos(th), lat_m + rr * np.sin(th), np.full_like(th, n_min)], ex, az, el)
        mk_ring.set_data(ring[:, 0], ring[:, 1]); mk_ring.set_alpha(pa * (0.5 + 0.5 * beat))
        mk_dot.set_offsets([q]); mk_dot.set_alpha(pa)
        mk_txt.xy = tuple(q); mk_txt.set_alpha(pa)
        mk_sub.xy = tuple(q); mk_sub.set_alpha(pa * 0.9)

        # the voyage
        s = ss(T_SHIP0, T_SHIP1, t)
        lon_s = SHIP_LON[0] + (SHIP_LON[1] - SHIP_LON[0]) * s
        tr_lon = np.linspace(max(SHIP_LON[0], lon_s - 7.0), lon_s, 14)
        tr = np.c_[tr_lon, np.full_like(tr_lon, SHIP_LAT), geoid(np.c_[np.full_like(tr_lon, SHIP_LAT), tr_lon])]
        qt = proj(tr, ex, az, el)
        wake.set_segments(np.stack([qt[:-1], qt[1:]], axis=1))
        ramp = np.linspace(0, 1, len(qt) - 1)
        wake.set_color(np.c_[np.tile(to_rgb(TEAL), (len(ramp), 1)), 0.7 * ramp * ss(T_SHIP0, T_SHIP0 + 0.6, t)])
        qs = qt[-1]
        va = ss(T_SHIP0 - 0.3, T_SHIP0 + 0.6, t) * (1 - ss(T_SHIP1 + 0.2, T_SHIP1 + 1.2, t))
        ship.set_data([qs[0]], [qs[1]]); ship.set_alpha(va)
        ship_glow.set_data([qs[0]], [qs[1]]); ship_glow.set_alpha(0.16 * va)
        n_s = float(geoid([[SHIP_LAT, lon_s]])[0])
        counter.set_text(f"GEOID  {n_s:+.0f} m" if t > T_SHIP0 - 0.3 else "")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else 14.0
        frame(t)
        fig.savefig("door09_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door09_still.png (t={t}s)")
        return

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
