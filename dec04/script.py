"""
#AdventOfGIS | Door 4: Cadastral / Parcel Mesh | Venice
Music: Barcarolle (Offenbach) - 6/8 gondola sway drives the mesh.

Intro: the Vltava (door 3) morphs into the Canal Grande, then the parcel mesh
grows around it. If the river lines can't be loaded, the intro is skipped.

Usage:
  python door04_venice_parcel_mesh.py --still        # preview PNG (mid-sway)
  python door04_venice_parcel_mesh.py --still=2.2    # preview at t = 2.2 s (river morph)
  python door04_venice_parcel_mesh.py                # full video (+ audio if found)
  python door04_venice_parcel_mesh.py --demo         # fake data, no downloads (testing)

Needs: geopandas, osmnx, shapely, matplotlib, numpy, ffmpeg.
"""
import os, sys, time, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- config
PARCELS = "data/venezia_parcels.gpkg"      # optional: INSPIRE / cadastral parcels
RIVER_FILE = "data/vltava.geojson"         # optional: your door-3 river line (else OSM)
AUDIO = "audio/barcarolle.mp3"             # your CC / public-domain recording
AUDIO_START = 0.0                          # seconds into the track
OUT = "door04_venice_parcel_mesh.mp4"
W, H, DPI, FPS = 1080, 1080, 100, 30
BAR = 2.2                                  # seconds per 6/8 bar -> tune to the recording
BBOX = (12.295, 45.418, 12.372, 45.450)    # Venice: historic centre + Giudecca
VLTAVA_BBOX = (14.36, 50.00, 14.50, 50.14) # Prague
CRS = 32633                                # UTM 33N (covers both cities)
AUTHOR = "Sara AHARON"
N_LINE = 300

BG = "#0a0618"
CMAP = LinearSegmentedColormap.from_list(
    "venice", ["#00e5ff", "#7b5cff", "#ff2e97", "#ffd166"])  # small -> large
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
    for attempt in range(8):
        ox.settings.overpass_url = MIRRORS[attempt % len(MIRRORS)]
        try:
            return ox.features_from_polygon(box(*bbox), tags=tags)
        except Exception as e:
            wait = min(10 * 2 ** (attempt // 3), 60)
            print(f"[!] {ox.settings.overpass_url} failed ({type(e).__name__}), retry in {wait}s")
            time.sleep(wait)
    return None


def load_polys(demo=False):
    """Exterior rings (metres, UTM) + source string."""
    if demo:
        rng = np.random.default_rng(4)
        polys = []
        for x in np.arange(0, 6000, 55):
            for y in np.arange(0, 3500, 45):
                if abs(y - (np.sin(x / 700) * 600 + 1700)) < 130:
                    continue  # fake "canal"
                w, h = rng.uniform(20, 50), rng.uniform(18, 40)
                polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
        return polys, "demo data"

    import geopandas as gpd
    from shapely.geometry import box
    if os.path.exists(PARCELS):
        g = gpd.read_file(PARCELS)
        src = "Cadastral parcels (Agenzia delle Entrate, INSPIRE)"
    else:
        cache = "data/venice_osm_buildings.gpkg"
        if os.path.exists(cache):
            g = gpd.read_file(cache)
        else:
            g = get_osm(BBOX, {"building": True})
            if g is None:
                sys.exit("Overpass is down. Try later, or export buildings from QGIS "
                         "(QuickOSM) to data/venezia_parcels.gpkg")
            g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])][["geometry"]]
            os.makedirs("data", exist_ok=True)
            g.to_file(cache, driver="GPKG")
        src = "© OpenStreetMap contributors (building footprints)"
    g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS)
    clip_box = gpd.GeoSeries([box(*BBOX)], crs=4326).to_crs(CRS).iloc[0]
    g = gpd.clip(g, clip_box).explode(index_parts=False)
    g = g[g.area > 5]
    return [np.asarray(p.exterior.coords) for p in g.geometry], src


def longest_line(geoms):
    from shapely.ops import linemerge
    lines = []
    for geom in geoms:
        if geom.geom_type == "LineString":
            lines.append(geom)
        elif geom.geom_type == "MultiLineString":
            lines.extend(geom.geoms)
    m = linemerge(lines)
    if m.geom_type == "MultiLineString":
        m = max(m.geoms, key=lambda l: l.length)
    return m


def resample(line, n=N_LINE):
    return np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, n)])


def align(src, dst):
    """Similarity transform: put src's endpoints on dst's endpoints (try both directions)."""
    def run(s_xy):
        s = s_xy[:, 0] + 1j * s_xy[:, 1]
        d = dst[:, 0] + 1j * dst[:, 1]
        k = (d[-1] - d[0]) / (s[-1] - s[0])
        o = (s - s[0]) * k + d[0]
        return np.c_[o.real, o.imag]
    a, b = run(src), run(src[::-1])
    return a if np.abs(a - dst).mean() <= np.abs(b - dst).mean() else b


def load_lines(demo=False):
    """(vltava aligned onto canal, canal) as N x 2 arrays, or None."""
    if demo:
        x = np.linspace(0, 6000, N_LINE)
        canal = np.c_[x, np.sin(x / 700) * 600 + 1700]
        t = np.linspace(0, 1, N_LINE)
        vlt = np.c_[800 + 4200 * t + 500 * np.sin(5 * t), 600 + 2800 * t ** 1.6]
        return align(vlt, canal), canal
    import geopandas as gpd
    os.makedirs("data", exist_ok=True)

    def named(path, bbox, tags, name):
        if os.path.exists(path):
            g = gpd.read_file(path)
        else:
            g = get_osm(bbox, tags)
            if g is None or "name" not in g:
                return None
            g = g[g["name"].astype(str).str.contains(name, na=False)]
            g = g[g.geom_type.isin(["LineString", "MultiLineString"])][["geometry"]]
            if g.empty:
                return None
            g.to_file(path, driver="GPKG")
        return longest_line(g.to_crs(CRS).geometry)

    try:
        canal = named("data/canal_grande_osm.gpkg", BBOX, {"waterway": True}, "Canal Grande")
        if os.path.exists(RIVER_FILE):
            g = gpd.read_file(RIVER_FILE)
            if g.crs is None:
                g = g.set_crs(4326)
            vlt = longest_line(g.to_crs(CRS).geometry)
        else:
            vlt = named("data/vltava_osm.gpkg", VLTAVA_BBOX, {"waterway": True}, "Vltava")
        if canal is None or vlt is None:
            return None
        c = resample(canal)
        return align(resample(vlt), c), c
    except Exception as e:
        print(f"[!] river intro skipped ({type(e).__name__}: {e})")
        return None


# ---------------------------------------------------------------- render
def main():
    demo = "--demo" in sys.argv
    polys, source = load_polys(demo)
    lines = load_lines(demo)
    if lines is None:
        print("[!] no river lines - skipping the Vltava intro")
    R = 3.0 if lines is not None else 0.0          # river intro length (s)

    T_TITLE = 0.8
    T_B0, T_B1 = 1.5 + R, 10.5 + R                 # mesh draws in
    T_F0, T_F1 = 8.0 + R, 13.0 + R                 # fills + sway swell
    DUR = 19.0 + R
    T_END0, T_END1 = DUR - 2.5, DUR - 0.2          # fade to dark with the music

    n = len(polys)
    cent = np.array([p.mean(axis=0) for p in polys])
    area = np.array([0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) -
                               np.dot(p[:, 1], np.roll(p[:, 0], 1))) for p in polys])
    la = np.log10(area)
    lo, hi = np.percentile(la, [3, 97])
    base = CMAP(np.clip((la - lo) / (hi - lo), 0, 1))

    xmin, ymin = cent.min(axis=0)
    xmax, ymax = cent.max(axis=0)
    xn = (cent[:, 0] - xmin) / (xmax - xmin)
    rng = np.random.default_rng(1)
    reveal_t = T_B0 + (T_B1 - T_B0 - 0.8) * np.clip(xn + rng.normal(0, 0.03, n), 0, 1)

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.03, 0.10, 0.94, 0.72])
    ax.set_facecolor(BG); ax.set_aspect("equal"); ax.axis("off")
    pad = 120
    ax.set_xlim(xmin - pad, xmax + pad); ax.set_ylim(ymin - pad, ymax + pad)

    pc = PolyCollection(polys, linewidths=0.45)
    ax.add_collection(pc)
    (glow,) = ax.plot([], [], color="#00e5ff", lw=10, alpha=0, solid_capstyle="round")
    (river,) = ax.plot([], [], color="#aaf6ff", lw=2.8, alpha=0, solid_capstyle="round")

    title = fig.text(0.06, 0.93, "Cadastral / Parcel Mesh · Venice", color="white",
                     size=26, weight="bold", alpha=0)
    sub = fig.text(0.06, 0.895, "empty space = canals", color="#ff2e97",
                   size=14, alpha=0)
    hint = fig.text(0.06, 0.855, "Vltava  →  Canal Grande", color="#00e5ff", size=13, alpha=0)
    counter = fig.text(0.94, 0.93, "", color="#00e5ff", size=14, ha="right", weight="bold")
    fig.text(0.94, 0.895, "DOOR 4 / 24", color="#8a93b0", size=11, ha="right")
    fig.text(0.06, 0.04, f"#AdventOfGIS | Door 4: Cadastral / Parcel Mesh | {AUTHOR}",
             color="#8a93b0", size=8)
    fig.text(0.06, 0.022, f"Data: {source}  |  Music: Offenbach, Barcarolle",
             color="#8a93b0", size=8)

    # legend: "Parcel area  small [gradient] large"
    ly = 0.087
    fig.text(0.06, ly, "Parcel area", color="#8a93b0", size=11, va="center")
    fig.text(0.205, ly, "small", color="#8a93b0", size=11, va="center", ha="right")
    lax = fig.add_axes([0.213, ly - 0.007, 0.15, 0.014]); lax.axis("off")
    lax.imshow(np.linspace(0, 1, 100)[None, :], cmap=CMAP, aspect="auto")
    fig.text(0.372, ly, "large", color="#8a93b0", size=11, va="center")

    veil = plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BG,
                         edgecolor="none", alpha=0, zorder=1000)
    fig.add_artist(veil)

    def frame(t):
        prog = ss(0, 1, (t - reveal_t) / 0.7)
        sway = 0.5 + 0.5 * np.sin(2 * np.pi * (t / BAR - xn * 0.9))   # gondola wave
        swell = ss(T_B0 + 2, T_F0, t)
        pulse = 1 - 0.35 * swell + 0.7 * swell * sway
        fill = ss(T_F0, T_F1, t)

        edge = base.copy(); edge[:, 3] = np.clip(prog * (0.55 + 0.45 * sway), 0, 1)
        face = base.copy(); face[:, 3] = np.clip(prog * fill * 0.60 * pulse, 0, 1)
        pc.set_edgecolor(edge); pc.set_facecolor(face)

        title.set_alpha(ss(0.0, T_TITLE, t)); sub.set_alpha(ss(0.4, T_TITLE + 0.6, t))
        counter.set_text(f"{int((prog > 0.5).sum()):,} parcels")

        if lines is not None:
            V, C = lines
            m = ss(1.4, R, t)                         # Vltava -> Canal Grande
            pts = (1 - m) * V + m * C
            k = max(2, int(ss(0.0, 1.2, t) * len(pts)))
            a = 1 - 0.85 * ss(R, R + 3, t)            # river stays as a faint glow
            river.set_data(pts[:k, 0], pts[:k, 1]); river.set_alpha(a)
            glow.set_data(pts[:k, 0], pts[:k, 1]); glow.set_alpha(0.18 * a)
            hint.set_alpha(ss(0.3, 1.0, t) * (1 - ss(R - 0.5, R + 0.5, t)))

        veil.set_alpha(ss(T_END0, T_END1, t))
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    still = [a for a in sys.argv if a.startswith("--still")]
    if still:
        t = float(still[0].split("=")[1]) if "=" in still[0] else 12.0 + R
        frame(t)
        fig.savefig("door04_still.png", facecolor=BG, dpi=DPI)
        print(f"saved door04_still.png (t={t}s)"); return

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if os.path.exists(AUDIO):
        cmd += ["-ss", str(AUDIO_START), "-i", AUDIO,
                "-af", f"afade=t=in:d=1.5,afade=t=out:st={DUR - 2.5}:d=2.5",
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
