#!/usr/bin/env python3
"""
#AdventOfGIS | Day 7: Bathymetry & Sonar Sweep
Baie de Douarnenez, Brittany - the legend of the drowned city of Ys

A sonar scope sweeps clockwise over real bathymetry, painting the seabed as the
beam passes, then "pings" a contact where legend says Ys sank.

USAGE
  # 1) quick look with synthetic DEMO seabed (no data needed)
  python day07_sonar_sweep_ys.py --seconds 20 --out day07_demo.mp4

  # 2) real data: download a GEBCO subset (GeoTIFF or NetCDF) for the bbox the
  #    script prints, then:
  python day07_sonar_sweep_ys.py --gebco gebco_douarnenez.nc \
         --audio debussy_cathedrale.mp3 --audio-start 0 --out day07.mp4

  # single still to check the look
  python day07_sonar_sweep_ys.py --preview 9.0 --out still.png

Needs: numpy, scipy, matplotlib, ffmpeg, and xarray+netCDF4 (for .nc) or rasterio (for .tif)
GEBCO grid download: https://download.gebco.net  (draw the bbox, choose 2D netCDF or GeoTIFF)
"""
import argparse
import math
import subprocess
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from scipy import ndimage as ndi

# ----------------------------------------------------------------- settings
AUTHOR = "Sara AHARON"
DAY, THEME = 7, "Bathymetry & Sonar Sweep"
TITLE = "The Drowned City of Ys"
SUBTITLE = "Bathymetry & Sonar Sweep \u00b7 Baie de Douarnenez, Brittany"

CENTER = (48.13, -4.48)      # lat, lon of map centre
HALF_KM = 27.0               # half-width of the (square) map in km
SHIP = (48.14, -4.47)        # sonar position (snapped to water if needed)
YS = (48.12, -4.40)          # legend: Ys lies beneath the bay (snapped to ~10-30 m of water)

W, H = 1080, 1350            # 4:5 portrait works well on LinkedIn / Facebook
FPS, SECONDS = 30, 20
T0 = 1.0                     # sweep starts
ROT_SEC = 5.0                # seconds per rotation
T_CONTACT = 10.3             # city ping starts
MAX_DEPTH = 110.0            # colour ramp saturates here (m)

BG = "#0a0614"
TEAL, PINK, GOLD, PURPLE = "#38e0d0", "#ff4fa3", "#f4a940", "#8b6cf0"
GREY = "#8a93b0"


# --------------------------------------------------------------------- data
def bbox(center=CENTER, half_km=HALF_KM):
    lat, lon = center
    dlat = half_km / 111.0
    dlon = half_km / (111.0 * math.cos(math.radians(lat)))
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon  # S, N, W, E


def load_elev(path, bb):
    """Return a north-up elevation array (m, negative = sea) for the bbox."""
    s, n, w, e = bb
    if path.lower().endswith((".tif", ".tiff")):
        import rasterio
        from rasterio.windows import from_bounds
        with rasterio.open(path) as src:
            win = from_bounds(w, s, e, n, src.transform)
            return src.read(1, window=win, boundless=True, fill_value=0).astype("float32")
    import xarray as xr
    ds = xr.open_dataset(path)
    name = "elevation" if "elevation" in ds else list(ds.data_vars)[0]
    da = ds[name]
    latn = "lat" if "lat" in da.coords else "latitude"
    lonn = "lon" if "lon" in da.coords else "longitude"
    lats = da[latn].values
    lat_slice = slice(n, s) if lats[0] > lats[-1] else slice(s, n)
    da = da.sel({latn: lat_slice, lonn: slice(w, e)})
    arr = da.values.astype("float32")
    if da[latn].values[0] < da[latn].values[-1]:
        arr = arr[::-1]
    return arr


def demo_elev(shape=(420, 420), seed=7):
    """Synthetic bay-shaped seabed. DEMO ONLY - not real data."""
    rng = np.random.default_rng(seed)
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    x = x / nx
    y = 1 - y / ny
    noise = ndi.gaussian_filter(rng.normal(size=shape), 14)
    noise /= noise.std()
    bay = np.hypot(x - 0.5, y - 0.46) - 0.22
    mouth = np.maximum(np.abs(y - 0.46) - 0.08, np.abs(x - 0.36) - 0.14)
    sdf = np.minimum(np.minimum(bay, mouth), x - 0.22) + 0.015 * noise
    sea = sdf < 0
    d_sea = ndi.distance_transform_edt(sea)
    d_land = ndi.distance_transform_edt(~sea)
    fine = ndi.gaussian_filter(rng.normal(size=shape), 4)
    fine /= fine.std()
    xs = np.clip((0.42 - x) / 0.35, 0, 1) ** 1.5
    depth = 3 + 38 * (1 - np.exp(-d_sea / 40.0)) + 90 * xs + 2.5 * fine
    land = 2 + 120 * (1 - np.exp(-d_land / 60.0)) + 12 * np.abs(noise)
    return np.where(sea, -np.clip(depth, 1, None), land).astype("float32")


# -------------------------------------------------------------- base raster
def build_base(elev, N, half_km):
    e = ndi.zoom(elev, (N / elev.shape[0], N / elev.shape[1]), order=3)
    e = ndi.gaussian_filter(e, 1.2)
    water = e < 0
    depth = np.where(water, -e, 0.0)

    # hillshade (az 315, alt 45), vertical exaggeration x6
    cell = 2 * half_km * 1000.0 / N
    ex = 6.0
    dzdx = np.gradient(e, axis=1) / cell * ex
    dzdy = -np.gradient(e, axis=0) / cell * ex
    slope = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.arctan2(dzdy, -dzdx)
    az, zen = np.radians(135.0), np.radians(45.0)
    shade = np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(az - aspect)
    shade = np.clip(shade, 0, 1)

    wcmap = LinearSegmentedColormap.from_list(
        "sonar", [(0, "#38e0d0"), (0.12, "#27b3c9"), (0.35, "#5a46c8"), (0.7, "#2a1a64"), (1, "#130a34")])
    lcmap = LinearSegmentedColormap.from_list("land", ["#2a1745", "#5b3a78"])
    rgb_w = wcmap(np.clip(depth / MAX_DEPTH, 0, 1))[..., :3]
    rgb_l = lcmap(np.clip(e / 120.0, 0, 1))[..., :3] * 0.7
    rgb = np.where(water[..., None], rgb_w, rgb_l) * (0.55 + 0.6 * shade[..., None])

    # contours: every 10 m, bold every 50 m (water only)
    lv10 = np.floor(depth / 10).astype(int)
    lv50 = np.floor(depth / 50).astype(int)

    def edges(lv):
        return (lv != np.roll(lv, 1, 0)) | (lv != np.roll(lv, 1, 1))

    ok = water & (depth > 3) & (depth < 150)
    minor = ndi.binary_dilation(edges(lv10) & ok, iterations=1)
    major = ndi.binary_dilation(edges(lv50) & ok, iterations=1)
    pink = np.array(matplotlib.colors.to_rgb(PINK))
    gold = np.array(matplotlib.colors.to_rgb(GOLD))
    rgb = np.where(minor[..., None], rgb * 0.7 + pink * 0.3, rgb)
    rgb = np.where(major[..., None], rgb * 0.25 + gold * 0.75, rgb)

    # coastline
    coast = ndi.binary_dilation(water ^ ndi.binary_erosion(water), iterations=1)
    rgb = np.where(coast[..., None], np.array([0.75, 1.0, 0.98]), rgb)
    return np.clip(rgb, 0, 1).astype("float32"), depth.astype("float32"), water


def snap_water(px, py, water, depth, prefer=None, max_px=None):
    """Move (px, py) to a water pixel; optionally prefer a depth range (lo, hi)."""
    N = water.shape[0]
    px, py = int(np.clip(px, 0, N - 1)), int(np.clip(py, 0, N - 1))
    if prefer is not None:
        yy, xx = np.mgrid[0:N, 0:N]
        dist = np.hypot(xx - px, yy - py)
        ok = water & (depth >= prefer[0]) & (depth <= prefer[1])
        if max_px:
            ok &= dist < max_px
        if ok.any():
            i = np.argmin(np.where(ok, dist, 1e9))
            return int(i % N), int(i // N)
    if water[py, px]:
        return px, py
    idx = ndi.distance_transform_edt(~water, return_indices=True)[1]
    return int(idx[1][py, px]), int(idx[0][py, px])


# ---------------------------------------------------------------- the city
def city_artists(ax, cx, cy, S):
    """Ys as a sonar return: wall, street grid, towers, cathedral cross, sea-dike."""
    arts = []
    rot = math.radians(18)
    c, s_ = math.cos(rot), math.sin(rot)

    def R(x, y):
        return cx + (x * c - y * s_) * S, cy + (x * s_ + y * c) * S

    def line(pts, color, lw, a):
        xs, ys = zip(*[R(*p) for p in pts])
        glow, = ax.plot(xs, ys, color=color, lw=lw * 3.2, alpha=0, solid_capstyle="round", zorder=6)
        core, = ax.plot(xs, ys, color=color, lw=lw, alpha=0, solid_capstyle="round", zorder=7)
        arts.append((glow, a * 0.22))
        arts.append((core, a))

    wall = [(-1, -0.8), (1, -0.8), (1, 0.8), (-1, 0.8), (-1, -0.8)]
    line(wall, PINK, 1.4, 0.95)
    for gx in np.linspace(-0.75, 0.75, 6):
        line([(gx, -0.8), (gx, 0.8)], TEAL, 0.7, 0.55)
    for gy in np.linspace(-0.55, 0.55, 5):
        line([(-1, gy), (1, gy)], TEAL, 0.7, 0.55)
    # sea-dike on the west side
    th = np.linspace(-1.1, 1.1, 40)
    line([(-1.35 - 0.12 * np.cos(t * 1.4), t * 0.8) for t in th], GOLD, 2.0, 0.9)
    # cathedral cross + towers
    line([(0, -0.28), (0, 0.28)], GOLD, 2.2, 1.0)
    line([(-0.16, 0.08), (0.16, 0.08)], GOLD, 2.2, 1.0)
    pts = [R(x, y) for x, y in [(-0.8, -0.62), (0.8, -0.62), (-0.8, 0.62), (0.8, 0.62), (0.0, -0.62), (0.0, 0.62)]]
    tw = ax.scatter(*zip(*pts), s=26, marker="s", color=GOLD, alpha=0, zorder=8)
    arts.append((tw, 1.0))
    return arts


# ---------------------------------------------------------------- animation
def smooth(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gebco", help="GEBCO NetCDF/GeoTIFF subset (omit for synthetic DEMO)")
    ap.add_argument("--audio", help="audio file to mux (e.g. Debussy recording)")
    ap.add_argument("--audio-start", type=float, default=0.0, help="start offset in the audio (s)")
    ap.add_argument("--out", default="day07_sonar_sweep.mp4")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--preview", type=float, help="render one PNG frame at this time (s) and exit")
    a = ap.parse_args()

    bb = bbox()
    print("GEBCO bbox for download -> N {:.3f}  S {:.3f}  W {:.3f}  E {:.3f}".format(bb[1], bb[0], bb[2], bb[3]))
    demo = a.gebco is None
    elev = demo_elev() if demo else load_elev(a.gebco, bb)
    if demo:
        print("!! DEMO DATA (synthetic seabed). Pass --gebco for the real thing.")

    N = int(round(0.88 * W))
    base, depth, water = build_base(elev, N, HALF_KM)

    s, n, w, e = bb

    def to_px(lat, lon):
        return (lon - w) / (e - w) * N, (n - lat) / (n - s) * N

    sx, sy = snap_water(*to_px(*SHIP), water, depth)
    cx, cy = snap_water(*to_px(*YS), water, depth, prefer=(10, 30), max_px=0.2 * N)
    km_px = 2 * HALF_KM / N
    ship_depth = float(depth[sy, sx])
    ys_depth = float(depth[cy, cx])

    # geometry maps
    yy, xx = np.mgrid[0:N, 0:N].astype("float32")
    dx, dy = xx - sx, sy - yy
    Rr = np.hypot(dx, dy)
    th = np.arctan2(dx, dy) % (2 * np.pi)      # clockwise from north
    Rmax = 0.5 * N
    inside = Rr <= Rmax
    omega = 2 * np.pi / ROT_SEC
    tau, floor_ = 1.6, 0.35
    teal = np.array(matplotlib.colors.to_rgb(TEAL), dtype="float32")
    pink = np.array(matplotlib.colors.to_rgb(PINK), dtype="float32")
    base = base * inside[..., None]

    # figure
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.06, 0.14, 0.88, N / H])
    ax.set_facecolor(BG)
    im = ax.imshow(np.zeros((N, N, 3), "float32"), extent=(0, N, N, 0), interpolation="bilinear", zorder=1)
    ax.set_xlim(0, N)
    ax.set_ylim(N, 0)
    ax.axis("off")

    # scope furniture
    ax.add_patch(Circle((sx, sy), Rmax, fill=False, ec=TEAL, lw=1.2, alpha=0.5, zorder=5))
    for km in (5, 10, 15, 20, 25):
        r = km / km_px
        if r < Rmax:
            ax.add_patch(Circle((sx, sy), r, fill=False, ec=TEAL, lw=0.6, alpha=0.18, zorder=5, ls=(0, (2, 4))))
            ax.text(sx + r * 0.707 + 3, sy - r * 0.707 - 3, f"{km} km", color=TEAL, alpha=0.5, fontsize=7,
                    family="monospace", zorder=5)
    ax.plot([sx], [sy], marker="o", ms=6, color="white", zorder=9)
    ax.plot([sx], [sy], marker="o", ms=14, mfc="none", mec="white", mew=0.8, alpha=0.6, zorder=9)

    mono = dict(family="monospace", fontsize=10, zorder=10)
    hud_tl = ax.text(14, 24, "", color=TEAL, **mono)
    hud_tr = ax.text(N - 14, 24, "", color=TEAL, ha="right", **mono)
    hud_bl = ax.text(14, N - 14, f"DEPTH  {ship_depth:4.0f} m", color=TEAL, **mono)
    hud_br = ax.text(N - 14, N - 14, f"RANGE  {Rmax * km_px:.0f} km", color=TEAL, ha="right", **mono)

    S_city = 0.055 * N
    city = city_artists(ax, cx, cy, S_city)
    pings = [Circle((cx, cy), 1, fill=False, ec=PINK, lw=1.6, alpha=0, zorder=8) for _ in range(3)]
    for p in pings:
        ax.add_patch(p)
    contact = ax.text(cx + S_city * 1.6, cy - S_city * 1.5, "", color=PINK, zorder=10, **{k: v for k, v in mono.items() if k != "zorder"})
    ys_lbl = ax.text(cx, cy + S_city * 1.55, "Y S", color=GOLD, ha="center", va="top", family="monospace",
                     fontsize=16, fontweight="bold", alpha=0, zorder=10)

    # text layout standard
    fig.text(0.06, 0.93, TITLE, color="white", fontsize=26, fontweight="bold")
    fig.text(0.06, 0.895, SUBTITLE, color=TEAL, fontsize=14)
    caption = fig.text(0.06, 0.112, "Legend: King Gradlon's city drowned beneath the bay \u2014 on quiet nights its bells still ring.",
                       color="white", fontsize=10.5, alpha=0)
    fig.text(0.06, 0.040, f"#AdventOfGIS | Day {DAY}: {THEME} | {AUTHOR}", color=GREY, fontsize=8)
    src = ("DEMO DATA: synthetic seabed, replace with GEBCO before posting" if demo else
           "Bathymetry: GEBCO Compilation Group (2024) GEBCO 2024 Grid \u00b7 Ys position is legend, not survey data")
    fig.text(0.06, 0.022, src, color=GREY, fontsize=8)

    # depth legend
    lax = fig.add_axes([0.06, 0.082, 0.30, 0.010])
    wc = LinearSegmentedColormap.from_list(
        "s", [(0, "#38e0d0"), (0.12, "#27b3c9"), (0.35, "#5a46c8"), (0.7, "#2a1a64"), (1, "#130a34")])
    lax.imshow(np.linspace(0, 1, 256)[None, :], cmap=wc, aspect="auto")
    lax.axis("off")
    fig.text(0.06, 0.066, "0 m", color=GREY, fontsize=8)
    fig.text(0.36, 0.066, f"{MAX_DEPTH:.0f}+ m", color=GREY, fontsize=8, ha="right")
    fig.text(0.94, 0.082, "contours every 10 m \u00b7 bold every 50 m", color=GREY, fontsize=8, ha="right")

    def render(t):
        ph = omega * (t - T0)
        if ph < 0:
            B = np.zeros((N, N), "float32")
            hud_tl.set_text("SONAR  \u25cb STANDBY")
            hud_tr.set_text("SWEEP   ---")
            lead = None
        else:
            th_rel = th
            revealed = (th_rel <= ph) if ph < 2 * np.pi else np.ones((N, N), bool)
            delta = (ph - th_rel) % (2 * np.pi)
            glow = np.exp(-delta / tau)
            B = (revealed * (floor_ + (1 - floor_) * glow)).astype("float32")
            lead = revealed * np.exp(-delta / 0.05)
            hud_tl.set_text("SONAR  \u25cf ACTIVE")
            hud_tr.set_text(f"SWEEP  {math.degrees(ph) % 360:5.1f}\u00b0")
        frame = base * B[..., None]
        if lead is not None:
            frame = frame + teal * (0.55 * lead * inside * (base.sum(-1) > 0))[..., None]
        # outgoing ping rings from the ship
        if t >= T0:
            period = 2.5
            for k in range(3):
                u = ((t - T0 - k * period / 3) % period) / period
                if t - T0 - k * period / 3 < 0:
                    continue
                r = u * Rmax
                ring = np.exp(-((Rr - r) / 2.2) ** 2) * (1 - u) * 0.45
                frame = frame + teal * (ring * inside)[..., None]
        # contact: pink pings from the city
        for k, p in enumerate(pings):
            u = (t - T_CONTACT - k * 0.9) / 2.6
            if 0 <= u <= 1:
                p.set_radius(10 + u * 150)
                p.set_alpha((1 - u) * 0.9)
            else:
                p.set_alpha(0)
        fade = smooth(t, T_CONTACT + 0.8, T_CONTACT + 3.2)
        shimmer = 0.88 + 0.12 * math.sin(t * 3.0)
        for art, amax in city:
            art.set_alpha(float(fade * amax * shimmer))
        blink = 1.0 if (t * 3) % 1 < 0.7 else 0.35
        if T_CONTACT <= t < T_CONTACT + 3.0:
            contact.set_text(f"CONTACT\nstructure at {ys_depth:.0f} m")
            contact.set_alpha(smooth(t, T_CONTACT, T_CONTACT + 0.4) * blink)
        else:
            contact.set_alpha(0)
        ys_lbl.set_alpha(float(smooth(t, T_CONTACT + 2.6, T_CONTACT + 4.2)))
        caption.set_alpha(float(smooth(t, T_CONTACT + 3.0, T_CONTACT + 5.0)))
        im.set_data(np.clip(frame, 0, 1))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    if a.preview is not None:
        buf = render(a.preview)
        plt.imsave(a.out if a.out.endswith(".png") else "preview.png", buf)
        print("wrote preview")
        return

    silent = a.out if not a.audio else a.out.replace(".mp4", "_silent.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
         "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-preset", "medium", "-movflags", "+faststart", silent],
        stdin=subprocess.PIPE)
    total = int(a.seconds * a.fps)
    for i in range(total):
        ff.stdin.write(render(i / a.fps).tobytes())
        if i % 60 == 0:
            print(f"frame {i}/{total}", flush=True)
    ff.stdin.close()
    ff.wait()

    if a.audio:
        fade_out = max(a.seconds - 1.5, 0)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-ss", str(a.audio_start), "-i", a.audio,
             "-t", str(a.seconds), "-af", f"afade=t=in:d=0.6,afade=t=out:st={fade_out}:d=1.5",
             "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", a.out],
            check=True)
        print("wrote", a.out, "(with audio)")
    else:
        print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
