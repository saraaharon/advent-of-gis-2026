"""
#AdventOfGIS | Door 6: Topographic Contours | Jotunheimen, Norway
Music: In the Hall of the Mountain King (Grieg) - one long accelerando, so the contours
climb faster and faster, and a pulse runs from the summit down on every "stomp".

Same layout as doors 4 / 5 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

DEM: put a GeoTIFF at data/jotunheimen_dem.tif  (EPSG:4326 or a metric CRS like UTM 33).
  Quick export with Google Earth Engine (code editor):
    var roi = ee.Geometry.Rectangle([7.35, 61.20, 9.25, 61.90]);
    var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().clip(roi);
    Export.image.toDrive({image: dem, description: 'jotunheimen_dem', region: roi,
                          scale: 30, crs: 'EPSG:4326', fileFormat: 'GeoTIFF'});
  (or Kartverket's 10 m terrain model from hoydedata.no - then set DEM_SOURCE below)

Usage:
  python door06_topographic_contours.py --still        # preview PNG (end of the build)
  python door06_topographic_contours.py --still=2.0    # preview at t = 2.0 s
  python door06_topographic_contours.py                # full video (+ audio if found)
  python door06_topographic_contours.py --demo         # synthetic terrain (testing)
  python door06_topographic_contours.py --dem=C:\\maps\\my_dem.tif   # DEM from another path

Needs: rasterio, scipy, pyproj, matplotlib (contourpy), numpy, ffmpeg.
"""
import os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LightSource
from scipy.ndimage import gaussian_filter
import contourpy as cp

# ---------------------------------------------------------------- config
DEM_FILE = "data/jotunheimen_dem.tif"
DEM_SOURCE = "Copernicus GLO-30 DEM"          # change if you use Kartverket etc.
AUDIO = "audio/hall_of_the_mountain_king.mp3"
AUDIO_START = 0.0
OUT = "door06_topographic_contours.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
BBOX = (7.35, 61.20, 9.25, 61.90)             # lon/lat crop (geographic DEMs)
CONTOUR_INT = 50                              # metres between contour lines
INDEX_EVERY = 5                               # every 5th line is thicker
SMOOTH = 1.2                                  # gaussian smoothing (grid cells)
BAR0 = 1.6                                    # seconds per "stomp" at the start -> tune to the recording
ACC = 0.6                                     # how much the stomp period shrinks by the end (0..0.9)
FJORD_INTRO = True                            # shoreline draws on first ("Strait -> Fjord")
AUTHOR = "Sara AHARON"
PEAKS = [("Galdhøpiggen", 8.3125, 61.6364), ("Glittertind", 8.5566, 61.6513)]

BG = "#0a0618"
TXT = "#8a93b0"
CMAP = LinearSegmentedColormap.from_list(
    "relief", ["#1d4ed8", "#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"])  # valley -> summit


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def load_dem(demo=False):
    """Return X, Y (1-D, metres, ascending), z (ny, nx), peaks [(name, x, y, elev)], source."""
    if demo:
        X = np.linspace(0, 101000, 700); Y = np.linspace(0, 77000, 520)
        gx, gy = np.meshgrid(X, Y)
        rng = np.random.default_rng(3)
        noise = gaussian_filter(rng.normal(size=gx.shape), 14) * 900
        z = (2400 * np.exp(-((gx - 55000) / 15000) ** 2 - ((gy - 40000) / 11000) ** 2)
             + 2200 * np.exp(-((gx - 72000) / 12000) ** 2 - ((gy - 42000) / 9000) ** 2)
             + 900 * np.exp(-((gx - 35000) / 25000) ** 2 - ((gy - 30000) / 20000) ** 2)
             + noise * (0.4 + gx / gx.max()) + 150)
        fjord = np.abs((gy - 18000) - 0.35 * (gx - 5000)) < 3500
        z = np.where(fjord & (gx < 45000), 0, z)
        z = np.maximum(z, 0)
        peaks = [("Galdhøpiggen", 55000, 40000, z[260, 380]), ("Glittertind", 72000, 42000, z[270, 500])]
        return X, Y, z, peaks, "synthetic terrain (demo)"

    import rasterio
    from pyproj import Transformer
    dem_file = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--dem=")), DEM_FILE)
    if not os.path.exists(dem_file):
        sys.exit(f"\nDEM not found: {os.path.abspath(dem_file)}\n"
                 "Export one (GEE code is at the top of this script), save it there, "
                 "or run with --dem=C:\\path\\to\\file.tif\n"
                 "To just test the look: python door06_topographic_contours.py --demo --still\n")
    with rasterio.open(dem_file) as src:
        z = src.read(1, masked=True).astype(float).filled(0.0)      # declared nodata -> sea level
        z = np.where(np.isfinite(z) & (z > -500), z, 0.0)           # NaN / junk values -> sea level
        t, crs = src.transform, src.crs
    ny, nx = z.shape
    xs = t.c + (np.arange(nx) + 0.5) * t.a
    ys = t.f + (np.arange(ny) + 0.5) * t.e
    if ys[0] > ys[-1]:
        z, ys = z[::-1], ys[::-1]
    geographic = crs is None or crs.is_geographic
    if geographic:
        xm = (xs >= BBOX[0]) & (xs <= BBOX[2]); ym = (ys >= BBOX[1]) & (ys <= BBOX[3])
        xs, ys, z = xs[xm], ys[ym], z[np.ix_(ym, xm)]
    step = max(1, int(np.ceil(max(z.shape) / 1400)))                # keep it light
    xs, ys, z = xs[::step], ys[::step], z[::step, ::step]
    z = np.maximum(gaussian_filter(z, SMOOTH), 0)
    lat0 = ys.mean()
    if geographic:
        X = (xs - xs[0]) * 111320 * np.cos(np.radians(lat0)); Y = (ys - ys[0]) * 110574
        to_dem = lambda lon, lat: (lon, lat)
    else:
        X = xs - xs[0]; Y = ys - ys[0]
        tr = Transformer.from_crs(4326, crs, always_xy=True)
        to_dem = lambda lon, lat: tr.transform(lon, lat)
    peaks = []
    for name, lon, lat in PEAKS:
        px, py = to_dem(lon, lat)
        j, i = np.argmin(np.abs(ys - py)), np.argmin(np.abs(xs - px))
        if 0 < i < len(xs) - 1 and 0 < j < len(ys) - 1:
            win = z[j - 3:j + 4, i - 3:i + 4]
            jj, ii = np.unravel_index(win.argmax(), win.shape)       # snap to local max
            peaks.append((name, X[i - 3 + ii], Y[j - 3 + jj], win.max()))
    return X, Y, z, peaks, DEM_SOURCE


# ---------------------------------------------------------------- render
def main():
    demo = "--demo" in sys.argv
    X, Y, z, peaks, source = load_dem(demo)
    zmax = float(np.nanmax(z))
    if not np.isfinite(zmax) or zmax < 100:
        sys.exit(f"DEM looks empty or wrong (max elevation = {zmax}). "
                 "Check that the GeoTIFF covers 7.35-9.25E, 61.20-61.90N and has real heights.")
    levels = np.arange(CONTOUR_INT, zmax, CONTOUR_INT)
    gen = cp.contour_generator(x=X, y=Y, z=z, line_type=cp.LineType.Separate)
    shore = [s for s in gen.lines(1.0) if len(s) > 8]
    contours = [[s for s in gen.lines(float(l)) if len(s) > 6] for l in levels]
    u = levels / zmax
    colors = CMAP(u)
    index = (np.arange(1, len(levels) + 1) % INDEX_EVERY == 0)

    R = 3.0 if (FJORD_INTRO and shore) else 0.0
    T_B0 = 1.5 + R
    D_BUILD = 10.0
    T_B1 = T_B0 + D_BUILD
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    # map window fitted to the axes aspect
    x0, x1, y0, y1 = X[0], X[-1], Y[0], Y[-1]
    ar = (W * 0.94) / (H * 0.72)
    w, h = x1 - x0, y1 - y0
    if w / h < ar:
        d = (h * ar - w) / 2; x0 -= d; x1 += d
    else:
        d = (w / ar - h) / 2; y0 -= d; y1 += d

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG); ax.axis("off")

    # faint hillshade underlay (fades in near the end of the build)
    ls = LightSource(azdeg=315, altdeg=38)
    shade = ls.hillshade(z, vert_exag=2.5, dx=float(X[1] - X[0]), dy=float(Y[1] - Y[0]))
    relief = np.clip((shade - np.median(shade)) * 2.2 + 0.25, 0, 1)   # flat ground stays dark
    tint = np.clip(relief[..., None] * np.array([0.55, 0.42, 1.0]), 0, 1)
    hs = ax.imshow(tint, extent=(X[0], X[-1], Y[0], Y[-1]), origin="lower",
                   interpolation="bilinear", alpha=0, zorder=0)
    ax.set_aspect("equal"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    lcs = []
    for i, segs in enumerate(contours):
        lc = LineCollection(segs, colors=[colors[i]], linewidths=1.25 if index[i] else 0.55,
                            alpha=0, zorder=2)
        ax.add_collection(lc); lcs.append(lc)
    shore_glow = LineCollection([], colors=["#00e5ff"], linewidths=7, alpha=0, zorder=3)
    shore_ln = LineCollection([], colors=["#aaf6ff"], linewidths=1.8, alpha=0, zorder=4)
    ax.add_collection(shore_glow); ax.add_collection(shore_ln)

    peak_dots, peak_txt = [], []
    for name, px, py, pe in peaks:
        peak_dots.append(ax.scatter([px], [py], s=26, c="#ffffff", alpha=0, zorder=6))
        peak_txt.append(ax.annotate(f"{name}  {pe:,.0f} m", (px, py), xytext=(7, 6),
                                    textcoords="offset points", color="#ffffff", size=9,
                                    weight="bold", alpha=0, zorder=7))

    title = fig.text(0.06, 0.93, "Topographic Contours · Norway", color="white",
                     size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Jotunheimen, the home of the giants", color="#ff2e97",
                   size=14, alpha=0)
    hint = fig.text(0.06, 0.855, "Strait  →  Fjord", color="#00e5ff", size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color="#00e5ff", size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 6 / 24", color=TXT, size=11, ha="right")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 6: Topographic Contours | {AUTHOR}",
             color=TXT, size=8)
    fig.text(0.06, 0.022, f"Data: {source}  |  Music: Grieg, In the Hall of the Mountain King",
             color=TXT, size=8)

    # legend: "Elevation  0 m [gradient] 2,469 m  ·  contours every 50 m"
    ly = 0.087
    fig.text(0.06, ly, "Elevation", color=TXT, size=11, va="center")
    fig.text(0.172, ly, "0 m", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.180, ly - 0.007, 0.15, 0.014]); lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.339, ly, f"{zmax:,.0f} m", color=TXT, size=11, va="center")
    fig.text(0.445, ly, f"·  contours every {CONTOUR_INT} m", color=TXT, size=11, va="center")

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    total = DUR - T_B0

    def frame(t):
        title.set_alpha(ss(0.0, 0.8, t)); sub.set_alpha(ss(0.4, 1.4, t))

        # intro: the shoreline draws on, then stays as the lowest line
        if shore:
            p = ss(0.2, R - 0.3, t) if R else 1.0
            segs = [s[:max(2, int(p * len(s)))] for s in shore]
            shore_glow.set_segments(segs); shore_ln.set_segments(segs)
            a = 1.0 if p > 0 else 0.0
            shore_ln.set_alpha(a * 0.95); shore_glow.set_alpha(0.16 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        # accelerando: the climbed fraction grows quadratically
        f = float(np.clip((t - T_B0) / D_BUILD, 0, 1)) ** 2
        # stomp phase with a shrinking period -> one summit-to-valley sweep per stomp
        tt = float(np.clip((t - T_B0) / total, 0, 0.999))
        phase = -(total / (ACC * BAR0)) * np.log(1 - ACC * tt) if t > T_B0 else 0.0
        ez = zmax * (1 - (phase % 1.0))
        gain = ss(0.15, 0.5, f)
        for i, lc in enumerate(lcs):
            vis = ss(u[i] - 0.015, u[i] + 0.03, f)
            boost = np.exp(-((levels[i] - ez) / (0.09 * zmax)) ** 2) * gain
            lc.set_alpha(float(np.clip(vis * (0.50 + 0.18 * index[i]) + vis * 0.5 * boost, 0, 1)))
            lc.set_linewidth((1.25 if index[i] else 0.55) * (1 + 1.1 * boost))

        hs.set_alpha(0.45 * ss(T_B1 - 3, T_B1 + 1, t))
        for dot, txt, (_, _, _, pe) in zip(peak_dots, peak_txt, peaks):
            a = ss(pe / zmax - 0.02, pe / zmax + 0.02, f)
            dot.set_alpha(a); txt.set_alpha(a)
        counter.set_text(f"{f * zmax:,.0f} m" if f < 1 else f"{zmax:,.0f} m")

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T_B1 + 1.5
        frame(t)
        fig.savefig("door06_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door06_still.png (t={t}s, {len(levels)} contour levels)"); return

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
    total_frames = int(DUR * FPS)
    for i in range(total_frames):
        proc.stdin.write(frame(i / FPS).tobytes())
        if i % 30 == 0:
            print(f"{i}/{total_frames}", end="\r")
    proc.stdin.close(); proc.wait()
    print(f"\nsaved {OUT}  ({DUR:.1f}s)")


if __name__ == "__main__":
    main()
