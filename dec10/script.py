"""
#AdventOfGIS | Door 10: NDVI / Spectral Raster Ramp | Nile Delta
Music: Triumphal March from Aida (Verdi) - the NDVI ramp marches up one class per bar.

Same layout as doors 4-8 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

Intro: the warped graticule of door 9 relaxes into a straight grid.
Then the raster is revealed class by class on the march beat: water first, then bare ground,
sparse, moderate and dense vegetation, and last the peak-green fan of the Delta, which flashes.

NDVI: put a single-band GeoTIFF (EPSG:4326, float NDVI) at data/nile_delta_ndvi.tif.
  Quick export with Google Earth Engine (code editor):
    var roi = ee.Geometry.Rectangle([29.8, 29.9, 32.8, 31.7]);
    var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(roi).filterDate('2025-02-15', '2025-03-31')    // winter crops; change the season
      .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10)).median().clip(roi);
    var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('NDVI');
    Export.image.toDrive({image: ndvi.toFloat(), description: 'nile_delta_ndvi', region: roi,
                          scale: 100, crs: 'EPSG:4326', fileFormat: 'GeoTIFF'});
  (the script block-averages big rasters down to about 1300 px, so scale 100 is fine)

Usage:
  python door10_nile_delta_ndvi.py --still        # preview PNG (end of the march)
  python door10_nile_delta_ndvi.py --still=2.0    # preview at t = 2.0 s (warped graticule)
  python door10_nile_delta_ndvi.py                # full video (+ audio if found)
  python door10_nile_delta_ndvi.py --demo         # synthetic delta, no files needed
  python door10_nile_delta_ndvi.py --ndvi=C:\\maps\\my_ndvi.tif

Needs: rasterio (real data only), scipy (demo only), matplotlib, numpy, ffmpeg.
"""
import os, sys, subprocess, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# ---------------------------------------------------------------- config
NDVI_FILE = "data/nile_delta_ndvi.tif"
DATA_SOURCE = "Sentinel-2 L2A (Copernicus), median Feb-Mar 2025"   # edit to match your export
AUDIO = "audio/triumphal_march_aida.mp3"       # your CC / public-domain recording
AUDIO_START = 0.0
OUT = "door10_nile_delta_ndvi.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 2.0                                      # seconds per bar -> tune to the recording
INTRO = True                                   # warped graticule -> straight grid at the start
AUTHOR = "Sara AHARON"

EDGES = [0.0, 0.12, 0.25, 0.40, 0.55]          # class breaks (NDVI); class 0 = water (< 0)
LABELS = ["Water", "Bare ground", "Sparse", "Moderate", "Dense", "Peak green"]
RANGES = ["NDVI < 0.00", "0.00 – 0.12", "0.12 – 0.25", "0.25 – 0.40", "0.40 – 0.55", "NDVI > 0.55"]
PLACES = [("Alexandria", 29.92, 31.20), ("Cairo", 31.24, 30.04), ("Port Said", 32.30, 31.26)]
NDVI_TOP = 0.8                                 # top of the colour ramp

BG = "#0a0618"
TXT = "#8a93b0"
WATER = "#1d4ed8"
CMAP = LinearSegmentedColormap.from_list(
    "ndvi", ["#3b1f6e", "#7b5cff", "#00e5ff", "#7dffb2", "#ffd166"])   # bare -> peak green


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def demo_ndvi():
    """Synthetic Nile-Delta-like NDVI (north-up). DEMO ONLY - not real data."""
    from scipy.ndimage import gaussian_filter
    nx, ny = 1100, 660
    lon = np.linspace(29.8, 32.8, nx); lat = np.linspace(31.7, 29.9, ny)
    X, Y = np.meshgrid(lon, lat)
    rng = np.random.default_rng(10)
    n1 = gaussian_filter(rng.normal(size=X.shape), 2.5); n1 /= n1.std()
    n2 = gaussian_filter(rng.normal(size=X.shape), 9); n2 /= n2.std()
    z = 0.09 + 0.02 * n1
    coast = 31.45 + 0.12 * np.sin((X - 30.0) * 1.6)
    sea = Y > coast
    half = 0.10 + 1.05 * np.clip((Y - 30.1) / 1.35, 0, 1)
    delta = (np.abs(X - 31.1) < half) & (Y > 30.05) & ~sea
    valley = (np.abs(X - 31.15) < 0.07) & (Y <= 30.1)
    canal = (np.abs(X - 32.35) < 0.03) & (Y > 29.95) & (Y < 31.2) & ~sea
    z = np.where(delta | valley, 0.50 + 0.10 * n1 + 0.10 * n2, z)
    z = np.where(canal, 0.25, z)
    for cx, cy, rx, ry in ((31.0, 31.32, 0.28, 0.07), (30.6, 31.40, 0.20, 0.05), (32.0, 31.28, 0.18, 0.06)):
        z = np.where(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 < 1, -0.2, z)
    z = np.where(sea, -0.25, z)
    z = np.clip(gaussian_filter(z, 0.8), -1, 0.92)
    return z, (lon[0], lon[-1], lat[-1], lat[0]), "demo data"


def load_ndvi(demo=False):
    """NDVI array (north-up, NaN = nodata), extent (left, right, bottom, top) in degrees, source."""
    if demo:
        return demo_ndvi()
    import rasterio
    path = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--ndvi=")), NDVI_FILE)
    if not os.path.exists(path):
        sys.exit(f"\nNDVI raster not found: {os.path.abspath(path)}\n"
                 "Export one (GEE code is at the top of this script) and save it there, "
                 "or run with --ndvi=C:\\path\\to\\file.tif\n"
                 "To just test the look: python door10_nile_delta_ndvi.py --demo --still\n")
    with rasterio.open(path) as src:
        z = src.read(1, masked=True).astype(float).filled(np.nan)
        t, crs = src.transform, src.crs
    if crs is not None and not crs.is_geographic:
        sys.exit("Please export the NDVI in EPSG:4326 (lon/lat degrees).")
    z[(z < -1) | (z > 1)] = np.nan
    step = max(1, int(np.ceil(max(z.shape) / 1300)))
    if step > 1:
        ny, nx = (z.shape[0] // step) * step, (z.shape[1] // step) * step
        blocks = z[:ny, :nx].reshape(ny // step, step, nx // step, step)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = np.nanmean(blocks, axis=(1, 3))
    left, top = t.c, t.f
    right = left + z.shape[1] * t.a * step
    bottom = top + z.shape[0] * t.e * step
    return z, (left, right, bottom, top), DATA_SOURCE


# ---------------------------------------------------------------- render
def main():
    demo = "--demo" in sys.argv
    ndvi, (el, er, eb, et), source = load_ndvi(demo)
    nd_max = float(np.nanmax(ndvi))
    if not np.isfinite(nd_max) or nd_max < 0.2:
        sys.exit(f"NDVI looks empty or wrong (max = {nd_max}). Check the export covers the Delta.")

    # classes: 0 water, 1..5 land, 6 nodata
    cls = np.digitize(np.nan_to_num(ndvi, nan=-9.0), EDGES)
    cls = np.where(np.isnan(ndvi), 6, cls)
    u = np.clip(np.nan_to_num(ndvi, nan=0.0) / NDVI_TOP, 0, 1)
    rgb = np.where((cls == 0)[..., None], np.array(to_rgb(WATER)), CMAP(u)[..., :3])
    uppers = EDGES + [min(nd_max, 0.99)]

    R = 3.0 if INTRO else 0.0
    T_TITLE = 0.8
    T_M0 = R + 0.8                                  # first class (water) on the first beat
    TK = [T_M0 + k * BAR for k in range(6)]         # one class per bar
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2

    # map window fitted to the axes aspect (x degrees are cos(lat) shorter than y degrees)
    lat0 = 0.5 * (eb + et); c = np.cos(np.radians(lat0))
    x0, x1, y0, y1 = el, er, eb, et
    ar = (W * 0.94) / (H * 0.72)
    wp, hp = (x1 - x0) * c, (y1 - y0)
    if wp / hp < ar:
        d = (hp * ar - wp) / 2 / c; x0 -= d; x1 += d
    else:
        d = (wp / ar - hp) / 2; y0 -= d; y1 += d

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG); ax.axis("off")
    im = ax.imshow(np.zeros(ndvi.shape + (4,)), extent=(el, er, eb, et), origin="upper",
                   interpolation="nearest", zorder=2)
    ax.set_aspect(1 / c); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    # graticule every 0.5 degrees (warped in the intro)
    lons = np.arange(np.ceil(x0 * 2) / 2, x1, 0.5)
    lats = np.arange(np.ceil(y0 * 2) / 2, y1, 0.5)
    lin_y = np.linspace(y0, y1, 160); lin_x = np.linspace(x0, x1, 160)
    grat = [("lon", v) for v in lons] + [("lat", v) for v in lats]
    glines = [ax.plot([], [], color="#00e5ff", lw=0.8, alpha=0, zorder=4)[0] for _ in grat]
    glabels = []
    for v in lons:
        glabels.append(ax.text(v, y0 + (y1 - y0) * 0.012, f"{v:g}°E", color=TXT, size=7,
                               ha="center", va="bottom", alpha=0, zorder=5))
    for v in lats:
        glabels.append(ax.text(x0 + (x1 - x0) * 0.008, v, f"{v:g}°N", color=TXT, size=7,
                               ha="left", va="bottom", alpha=0, zorder=5))

    place_art = []
    for name, lo, la in PLACES:
        if x0 < lo < x1 and y0 < la < y1:
            dot = ax.scatter([lo], [la], s=14, c="#ffffff", alpha=0, zorder=6)
            txt = ax.annotate(name, (lo, la), xytext=(6, 5), textcoords="offset points",
                              color="#ffffff", size=9, weight="bold", alpha=0, zorder=7)
            place_art.append((dot, txt))

    title = fig.text(0.06, 0.93, "NDVI Raster Ramp · Nile Delta", color="white",
                     size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "A green fan spread across the desert", color="#ff2e97",
                   size=14, alpha=0)
    hint = fig.text(0.06, 0.855, "Warped graticule  →  pixel grid", color="#00e5ff", size=13, alpha=0)
    cls_txt = fig.text(0.06, 0.855, "", color="#00e5ff", size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color="#00e5ff", size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 10 / 24", color=TXT, size=11, ha="right")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 10: NDVI / Spectral Raster Ramp | {AUTHOR}",
             color=TXT, size=8)
    fig.text(0.06, 0.022, f"Data: {source}  |  Music: Verdi, Triumphal March (Aida)",
             color=TXT, size=8)

    # legend: "NDVI  0 [gradient] 0.8+  ·  blue = water (NDVI < 0)"
    ly = 0.087
    fig.text(0.06, ly, "NDVI", color=TXT, size=11, va="center")
    fig.text(0.172, ly, "0", color=TXT, size=11, va="center", ha="right")
    lax = fig.add_axes([0.180, ly - 0.007, 0.15, 0.014]); lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.339, ly, f"{NDVI_TOP:g}+", color=TXT, size=11, va="center")
    fig.text(0.445, ly, "·  blue = water (NDVI < 0)", color=TXT, size=11, va="center")

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    def warp(x, y, amp):
        return x + amp * np.sin(2.4 * y + 1.0), y + 0.6 * amp * np.sin(2.9 * x + 0.7)

    def frame(t):
        beat = (0.5 + 0.5 * np.cos(2 * np.pi * (t - T_M0) / BAR)) ** 2     # march pulse, 1 per bar
        title.set_alpha(ss(0.0, T_TITLE, t)); sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))

        # graticule: warped -> straight, then a faint map grid
        amp = 0.30 * (1 - ss(0.5, R - 0.2, t)) if R else 0.0
        ga = ss(0.2, 0.9, t) * (1 - 0.65 * ss(R - 0.5, R + 0.8, t))
        for (kind, v), ln in zip(grat, glines):
            if kind == "lon":
                xs, ys = warp(np.full_like(lin_y, v), lin_y, amp)
            else:
                xs, ys = warp(lin_x, np.full_like(lin_x, v), amp)
            ln.set_data(xs, ys); ln.set_alpha(0.9 * ga)
        for lb in glabels:
            lb.set_alpha(ss(R - 0.5, R + 0.5, t) * 0.8)
        if R:
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        # the march: one NDVI class per bar, flash on the beat, peak green keeps pulsing
        a = np.array([ss(Tk, Tk + 0.35, t) for Tk in TK] + [0.0])
        fl = np.array([np.exp(-max(t - Tk, 0.0) / 0.55) * (t >= Tk) for Tk in TK] + [0.0])
        for k in (4, 5):
            if t >= TK[k] + 1.0:
                fl[k] += 0.22 * beat
        img = np.dstack([np.clip(rgb + (1 - rgb) * 0.55 * fl[cls][..., None], 0, 1),
                         (a[cls] * 0.95)[..., None]])
        im.set_data(img)

        k_now = int(sum(t >= Tk for Tk in TK)) - 1
        if k_now >= 0:
            cls_txt.set_text(f"{LABELS[k_now]}  ·  {RANGES[k_now]}")
            cls_txt.set_alpha(ss(TK[0] - 0.2, TK[0] + 0.3, t))
            counter.set_text(f"NDVI ≤ {uppers[k_now]:.2f}")
        else:
            counter.set_text("")

        pa = ss(TK[-1], TK[-1] + 1.0, t)
        for dot, txt in place_art:
            dot.set_alpha(pa); txt.set_alpha(pa)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a_ for a_ in sys.argv if a_.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else TK[-1] + 2.0
        frame(t)
        fig.savefig("door10_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door10_still.png (t={t}s, NDVI max {nd_max:.2f})"); return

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
