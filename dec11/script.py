"""
#AdventOfGIS | Door 11: Cumulative Fire Perimeter | Australia, Black Summer 2019-20
Sound: no music - a sonification of the daily hotspot counts (generated with numpy, nothing to license).

Same layout as doors 4-10 (1080x1080, title / subtitle / counter / legend / footer, fade to dark).

The map: every ~2.5 km cell is coloured by the DATE OF ITS FIRST FIRE DETECTION
(deep purple = September -> magenta -> orange -> gold = February) and revealed day by day,
1 Sep 2019 -> 29 Feb 2020. The leading edge of the fire glows. The counter is the date.
The timeline under the map is also the legend: bars = hotspots per day (colour = date),
a white dot is the playhead, and a gold star marks Christmas Day (Dec 25), when the fires were still burning.

The sound (all generated from the same data):
  crackle  - rate follows the number of hotspots detected that day
  rumble   - low noise + wind that swell with the cumulative burned area
  drone    - a low tone that slowly rises and brightens through the season
  bells    - a few soft music-box notes on Christmas Day, then back to the fire

DATA - NASA FIRMS archive (free, needs a map key): https://firms.modaps.eosdis.nasa.gov/download/
  Create a "custom area" request, SOUTH-EAST AUSTRALIA box (lon 136.5 to 154.5, lat -39.5 to -26.0),
  source VIIRS S-NPP 375m (and/or NOAA-20), date range 2019-09-01 -> 2020-02-29, format CSV.
  FIRMS limits the date range per request, so download in chunks (e.g. one per month) and save them as
  data/firms_2019_09.csv, data/firms_2019_10.csv ... - every data/firms_*.csv is read and merged.
  Columns used: latitude, longitude, acq_date, confidence (and "type" if present; only type 0 = vegetation fire is kept).

OPTIONAL coastline: data/australia_outline.geojson (Natural Earth 'admin 0' or 'admin 1 states' clipped to Australia).
  Without it the fire cells float on the dark background (still readable, the city dots help).

Usage:
  python door11_black_summer.py --still            # preview PNG (end of the season)
  python door11_black_summer.py --still=9.0        # preview at t = 9.0 s
  python door11_black_summer.py --demo --still     # synthetic fires, no files needed (DEMO ONLY)
  python door11_black_summer.py --audio-only       # just write the WAV and stop (listen first!)
  python door11_black_summer.py                    # full video with the generated sound
  python door11_black_summer.py --firms=C:\\maps\\firms\\*.csv

Needs: numpy, scipy, matplotlib, ffmpeg.
"""
import os, sys, glob, csv, json, wave, subprocess
from datetime import date, timedelta
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage as ndi
from scipy import signal

# ---------------------------------------------------------------- config
FIRMS_GLOB = "data/firms_.csv"
OUTLINE_FILE = "data/australia_outline.geojson"
DATA_SOURCE = "NASA FIRMS, VIIRS 375 m active fire (1 Sep 2019 - 29 Feb 2020)"
WAV = "door11_sonification.wav"
OUT = "door11_black_summer.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
AUTHOR = "Sara AHARON"

START, END = date(2019, 9, 1), date(2020, 2, 29)
N = (END - START).days + 1                       # 182 days
XMAS = (date(2019, 12, 25) - START).days         # day index of Christmas Day
LON0, LON1, LAT0, LAT1 = 136.5, 154.5, -39.5, -26.0
CELL = 0.025                                     # degrees (~2.5 km)
MIN_NEIGH = 3                                    # drop isolated hotspots (agri burns, noise): need >= 3 hit cells within 7x7
BIG = 1e6

T_TITLE = 0.8
T0 = 1.5                                         # season starts
SEASON = 16.0                                    # seconds for 182 days (~11 days / s)
DUR = 21.0
T_END0, T_END1 = DUR - 2.5, DUR - 0.2
SR = 44100

PLACES = [("Sydney", 151.21, -33.87), ("Melbourne", 144.96, -37.81), ("Canberra", 149.13, -35.28),
          ("Mallacoota", 149.75, -37.56), ("Kangaroo I.", 137.2, -35.8)]

BG = "#0a0618"
TXT = "#8a93b0"
GOLD = "#ffd166"
CMAP = LinearSegmentedColormap.from_list(
    "fire", ["#3b1f6e", "#ff2e97", "#ff7a1a", "#ffd166"])      # Sep -> Feb


def ss(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- data
def demo_hotspots():
    """Synthetic fire season. DEMO ONLY - not real data."""
    rng = np.random.default_rng(11)
    fires = [(152.2, -28.3, 5, 1.0), (150.1, -32.9, 56, 1.4), (152.4, -31.5, 70, 1.0),
             (150.3, -34.1, 100, 1.1), (148.2, -36.3, 110, 1.2), (147.6, -37.2, 115, 1.4),
             (149.7, -37.4, 120, 1.0), (137.0, -35.8, 140, 0.6), (149.3, -35.6, 140, 0.9)]
    lon, lat, day = [], [], []
    for cx, cy, s, rate in fires:
        ph = rng.uniform(0, 6.28)
        for d in range(s, min(s + 70, N)):
            r = rate * 0.14 * np.sqrt(d - s + 1)
            lam = 14 * (0.5 + 3.0 * np.exp(-((d - 120) / 25.0) ** 2))
            k = rng.poisson(lam)
            ang = rng.uniform(0, 2 * np.pi, k)
            rr = r * (1 + 0.40 * np.sin(3 * ang + ph) + 0.25 * np.sin(5 * ang + 2 * ph)) \
                * (0.75 + 0.25 * rng.uniform(size=k))
            lon.append(cx + rr * np.cos(ang) / 0.82 + rng.normal(0, 0.02, k))
            lat.append(cy + rr * np.sin(ang) + rng.normal(0, 0.02, k))
            day.append(np.full(k, d))
    lon.append(rng.uniform(LON0, LON1, 40)); lat.append(rng.uniform(LAT0, LAT1, 40))
    day.append(rng.integers(0, N, 40))                                   # stray noise points
    return np.concatenate(lon), np.concatenate(lat), np.concatenate(day).astype(int), "demo data"


def load_hotspots(demo=False):
    """Return lon, lat, day-index arrays (one entry per hotspot) and a source string."""
    if demo:
        return demo_hotspots()
    pat = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--firms=")), FIRMS_GLOB)
    files = sorted(glob.glob(pat))
    if not files:
        sys.exit(f"\nNo FIRMS CSV found for: {os.path.abspath(pat)}\n"
                 "Download VIIRS 375 m hotspots for SE Australia (instructions at the top of this script) "
                 "and save them as data/firms_*.csv, or run with --firms=C:\\path\\*.csv\n"
                 "To just test the look: python door11_black_summer.py --demo --still\n")
    lookup = {(START + timedelta(i)).isoformat(): i for i in range(N)}
    lon, lat, day = [], [], []
    for f in files:
        with open(f, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                d = lookup.get(r.get("acq_date"))
                if d is None:
                    continue
                if r.get("type", "0").strip() not in ("0", ""):
                    continue                                              # keep vegetation fires only
                cf = r.get("confidence", "n").strip().lower()
                if cf in ("l", "low"):
                    continue
                try:
                    if float(cf) < 30:
                        continue
                except ValueError:
                    pass
                lo, la = float(r["longitude"]), float(r["latitude"])
                if LON0 <= lo < LON1 and LAT0 <= la < LAT1:
                    lon.append(lo); lat.append(la); day.append(d)
    if not day:
        sys.exit("The FIRMS files were read but no hotspots fall in the date range / box. Check the export.")
    print(f"{len(day):,} hotspots from {len(files)} file(s)")
    return np.array(lon), np.array(lat), np.array(day), DATA_SOURCE


def build_grid(lon, lat, day):
    """First-detection day per cell (BIG = never burned), lightly cleaned and dilated."""
    nx = int(round((LON1 - LON0) / CELL)); ny = int(round((LAT1 - LAT0) / CELL))
    col = ((lon - LON0) / CELL).astype(int); row = ((LAT1 - lat) / CELL).astype(int)
    ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    fd = np.full((ny, nx), BIG)
    np.minimum.at(fd, (row[ok], col[ok]), day[ok])
    hit = fd < BIG
    dens = ndi.uniform_filter(hit.astype(float), 7) * 49
    fd = np.where(hit & (dens >= MIN_NEIGH - 0.01), fd, BIG)
    fd = ndi.minimum_filter(fd, size=3)                                   # bridge gaps between hotspots
    return fd


def load_outline():
    if not os.path.exists(OUTLINE_FILE):
        return []
    with open(OUTLINE_FILE, encoding="utf-8") as f:
        g = json.load(f)
    rings = []

    def geom(gm):
        if gm["type"] == "Polygon":
            rings.extend(gm["coordinates"])
        elif gm["type"] == "MultiPolygon":
            for p in gm["coordinates"]:
                rings.extend(p)
        elif gm["type"] == "GeometryCollection":
            for x in gm["geometries"]:
                geom(x)
    feats = g["features"] if g.get("type") == "FeatureCollection" else [g]
    for ft in feats:
        geom(ft["geometry"] if ft.get("type") == "Feature" else ft)
    return [np.array(r)[:, :2] for r in rings]


# ---------------------------------------------------------------- sound
def make_audio(counts, path):
    """Generated sonification: crackle ~ hotspots/day, rumble ~ cumulative, rising drone, Christmas bells."""
    n = int(DUR * SR); t = np.arange(n) / SR
    cs = np.convolve(counts, np.ones(5) / 5, mode="same").astype(float)
    cs /= max(cs.max(), 1.0)
    dayf = np.clip((t - T0) / SEASON * N - 0.5, 0, N - 1)
    inten = np.interp(dayf, np.arange(N), cs) ** 0.6
    cum = np.cumsum(counts).astype(float); cum /= max(cum[-1], 1.0)
    prog = np.interp(dayf, np.arange(N), cum)
    pt = np.clip((t - T0) / SEASON, 0, 1)

    def crackle(seed):
        r = np.random.default_rng(seed)
        step = SR // 100                                                   # 10 ms bins
        bins = n // step
        lam = (3 + 140 * inten[::step][:bins]) * 0.01
        k = r.poisson(lam)
        imp = np.zeros(n)
        for b in np.nonzero(k)[0]:
            for _ in range(k[b]):
                imp[b * step + r.integers(0, step)] += r.exponential(1.0) ** 1.5 * r.choice([-1.0, 1.0])
        ker = r.normal(size=240) * np.exp(-np.arange(240) / 35.0)
        y = signal.fftconvolve(imp, ker)[:n]
        y = signal.sosfilt(signal.butter(2, 1500, "highpass", fs=SR, output="sos"), y)
        return y / (y.std() + 1e-9) * 0.11

    def rumble_wind(seed):
        r = np.random.default_rng(seed)
        low = signal.sosfilt(signal.butter(2, 90, "low", fs=SR, output="sos"), r.normal(size=n))
        low = low / (low.std() + 1e-9) * (0.03 + 0.14 * prog)
        wd = signal.sosfilt(signal.butter(2, [250, 900], "band", fs=SR, output="sos"), r.normal(size=n))
        wd = wd / (wd.std() + 1e-9) * (0.01 + 0.06 * prog) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.17 * t + seed))
        return low + wd

    ph = 2 * np.pi * np.cumsum(55.0 * (1 + 0.5 * pt)) / SR
    drone = (np.sin(ph) + 0.5 * (0.3 + pt) * np.sin(2.004 * ph) + 0.3 * pt * np.sin(3.01 * ph)) / 1.8
    drone *= 0.11 * (0.4 + 0.6 * pt) * np.clip(t / 2.0, 0, 1)

    bells = np.zeros(n)
    tx = T0 + (XMAS + 0.5) / N * SEASON
    for i, f in enumerate([1046.5, 1318.5, 1568.0, 2093.0]):
        s = int((tx + 0.18 * i) * SR); L = int(2.5 * SR)
        if s + L > n:
            continue
        tt = np.arange(L) / SR
        note = (np.sin(2 * np.pi * f * tt)
                + 0.35 * np.sin(2 * np.pi * 2.76 * f * tt) * np.exp(-tt / 0.15)
                + 0.15 * np.sin(2 * np.pi * 5.4 * f * tt) * np.exp(-tt / 0.08)) * np.exp(-tt / 0.7)
        bells[s:s + L] += 0.10 * note

    fade = np.minimum(np.clip(t / 1.0, 0, 1), np.clip((DUR - t) / 2.5, 0, 1))
    stereo = np.stack([drone + bells + rumble_wind(1) + crackle(2),
                       drone + bells + rumble_wind(3) + crackle(4)], axis=1) * fade[:, None]
    stereo *= 0.85 / max(np.abs(stereo).max(), 1e-9)
    pcm = (stereo * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"saved {path}")


# ---------------------------------------------------------------- render
def main():
    demo = "--demo" in sys.argv
    lon, lat, day, source = load_hotspots(demo)
    counts = np.bincount(day, minlength=N)[:N]
    cum = np.concatenate([[0], np.cumsum(counts)])

    if "--audio-only" in sys.argv:
        make_audio(counts, WAV); return

    fd = build_grid(lon, lat, day)
    burned = fd < BIG
    if not burned.any():
        sys.exit("No burned cells after cleaning - check the export (or lower MIN_NEIGH).")
    idx = ndi.distance_transform_edt(~burned, return_distances=False, return_indices=True)
    rgb = CMAP(np.clip(fd[tuple(idx)] / (N - 1), 0, 1))[..., :3]         # colour = first-detection date

    # map window fitted to the axes aspect
    lat0 = 0.5 * (LAT0 + LAT1); c = np.cos(np.radians(lat0))
    x0, x1, y0, y1 = LON0, LON1, LAT0, LAT1
    ar = (W * 0.94) / (H * 0.65)
    wp, hp = (x1 - x0) * c, (y1 - y0)
    if wp / hp < ar:
        d = (hp * ar - wp) / 2 / c; x0 -= d; x1 += d
    else:
        d = (wp / ar - hp) / 2; y0 -= d; y1 += d

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.17, 0.94, 0.65])
    ax.set_facecolor(BG); ax.axis("off")
    for ring in load_outline():
        ax.plot(ring[:, 0], ring[:, 1], color="#3a3358", lw=0.7, zorder=1)
    im = ax.imshow(np.zeros(fd.shape + (4,)), extent=(LON0, LON1, LAT0, LAT1), origin="upper",
                   interpolation="bilinear", zorder=2)
    ax.set_aspect(1 / c); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    # graticule every 2 degrees
    lons = np.arange(np.ceil(x0 / 2) * 2, x1, 2.0); lats = np.arange(np.ceil(y0 / 2) * 2, y1, 2.0)
    for v in lons:
        ax.plot([v, v], [y0, y1], color="#00e5ff", lw=0.6, alpha=0.18, zorder=3)
        ax.text(v, y0 + (y1 - y0) * 0.012, f"{v:g}°E", color=TXT, size=7, ha="center", va="bottom", alpha=0.8)
    for v in lats:
        ax.plot([x0, x1], [v, v], color="#00e5ff", lw=0.6, alpha=0.18, zorder=3)
        ax.text(x0 + (x1 - x0) * 0.008, v, f"{abs(v):g}°S", color=TXT, size=7, ha="left", va="bottom", alpha=0.8)

    place_art = []
    for name, lo, la in PLACES:
        if x0 < lo < x1 and y0 < la < y1:
            dot = ax.scatter([lo], [la], s=14, c="#ffffff", alpha=0, zorder=6)
            txt = ax.annotate(name, (lo, la), xytext=(6, 5), textcoords="offset points",
                              color="#ffffff", size=9, weight="bold", alpha=0, zorder=7)
            place_art.append((dot, txt))

    title = fig.text(0.06, 0.93, "Fire Perimeter Growth · Australia", color="white",
                     size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "Christmas in the fire season", color="#ff2e97", size=14, alpha=0)
    hot_txt = fig.text(0.06, 0.855, "", color="#00e5ff", size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color="#00e5ff", size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 11 / 24", color=TXT, size=11, ha="right")
    xmas_txt = fig.text(0.07, 0.785, "★  Christmas Day · 25 Dec 2019", color=GOLD, size=15,
                        weight="bold", alpha=0, zorder=20)
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 11: Cumulative Fire Perimeter | {AUTHOR}", color=TXT, size=8)
    fig.text(0.06, 0.022, f"Data: {source}  |  Sound: generated from daily hotspot counts",
             color=TXT, size=8)
    fig.text(0.06, 0.075, "Colour = date of first detection  ·  bars = hotspots per day",
             color=TXT, size=9, va="center")

    # timeline = legend: bars coloured by date, playhead dot, Christmas star
    tl = fig.add_axes([0.06, 0.105, 0.88, 0.05]); tl.axis("off")
    hts = np.sqrt(counts) / max(np.sqrt(counts).max(), 1.0)
    bars = tl.bar(np.arange(N), hts, width=0.85, color=[CMAP(i / (N - 1)) for i in range(N)])
    tl.set_xlim(-1, N); tl.set_ylim(-0.5, 1.4)
    for mo in [date(2019, 9, 1), date(2019, 10, 1), date(2019, 11, 1), date(2019, 12, 1),
               date(2020, 1, 1), date(2020, 2, 1)]:
        tl.text((mo - START).days, -0.12, mo.strftime("%b"), color=TXT, size=7, ha="left", va="top")
    head_line = tl.axvline(0, color="white", lw=1.0, alpha=0)
    head_dot = tl.scatter([0], [1.1], s=34, c="white", alpha=0, zorder=5)
    star = tl.scatter([XMAS], [1.2], marker="*", s=110, c=GOLD, alpha=0, zorder=6)

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)
    t_xmas = T0 + (XMAS + 0.5) / N * SEASON

    def frame(t):
        title.set_alpha(ss(0.0, T_TITLE, t)); sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))
        dnow = float(np.clip((t - T0) / SEASON, 0, 1) * N)                # days elapsed (0..N)
        k = min(int(dnow), N - 1)

        age = dnow - fd                                                   # <0 = not yet burning
        a = np.clip(age, 0, 1)
        glow = np.exp(-np.maximum(age, 0) / 4.0) * (age >= 0)             # leading edge flares
        img = np.dstack([np.clip(rgb + (1 - rgb) * 0.6 * glow[..., None], 0, 1),
                         (a * (0.55 + 0.40 * glow))[..., None]])
        im.set_data(img)

        d_now = START + timedelta(days=k)
        counter.set_text(f"{d_now.day} {d_now.strftime('%b %Y')}")
        counter.set_alpha(ss(T0 - 0.4, T0 + 0.2, t))
        hot_txt.set_text(f"VIIRS hotspots detected: {int(np.interp(dnow, np.arange(N + 1), cum)):,}")
        hot_txt.set_alpha(ss(T0 - 0.3, T0 + 0.3, t))

        for i, b in enumerate(bars):
            b.set_alpha(0.95 if i <= k else 0.22)
        px = min(dnow, N - 1)
        pa = ss(T0 - 0.2, T0 + 0.3, t)
        head_line.set_xdata([px, px]); head_line.set_alpha(0.7 * pa)
        head_dot.set_offsets([[px, 1.1]]); head_dot.set_alpha(pa)
        star.set_alpha(0.35 + 0.65 * ss(t_xmas - 0.05, t_xmas + 0.3, t))
        xmas_txt.set_alpha(ss(t_xmas - 0.1, t_xmas + 0.25, t) * (1 - ss(t_xmas + 1.4, t_xmas + 2.2, t)))

        pl = ss(0.8, 1.6, t)
        for dot, txt in place_art:
            dot.set_alpha(pl); txt.set_alpha(pl)

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a_ for a_ in sys.argv if a_.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else T0 + SEASON + 0.5
        frame(t)
        fig.savefig("door11_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door11_still.png (t={t}s, {int(counts.sum()):,} hotspots)"); return

    make_audio(counts, WAV)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", WAV,
           "-c:a", "aac", "-b:a", "192k",
           "-t", str(DUR), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", OUT]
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
