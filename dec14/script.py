"""
#AdventOfGIS | Door 14: Expanding Travel-Time Isochrones | Buenos Aires
Subte + walk isochrones from Plaza de Mayo, 0 -> 60 min.  NO Overpass needed.

Put these 2 files next to the script (Buenos Aires open data, CABA):
  callejero.geojson            <- https://data.buenosaires.gob.ar/dataset/calles  (Callejero, GeoJSON)
  estaciones-de-subte.geojson  <- https://data.buenosaires.gob.ar/dataset/subte-estaciones  (GeoJSON)

pip install numpy scipy networkx matplotlib       (+ ffmpeg on PATH)
Run:  python door14_buenos_aires_isochrones.py
Out:  door14_silent.mp4  (+ door14.mp4 if la_cumparsita.mp3 exists)
Quick test render: set QUICK=1 (env var).
"""
import os, re, json, math
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap, to_rgba

# ---------------- settings ----------------
STREETS = "callejero.geojson"
STATIONS = "estaciones-de-subte.geojson"
ORIGIN = (-34.6083, -58.3712)          # Plaza de Mayo (lat, lon)
RADIUS = 11000                         # m, street data kept around origin
WALK_MS = 4.8 / 3.6                    # 4.8 km/h
SUBTE_MS = 32 / 3.6                    # 32 km/h average
TRACK_FACTOR = 1.1                     # real track is longer than the straight line
DWELL_S = 25                           # per station stop
ACCESS_S = 120                         # street <-> platform (each way; transfer = 2x)
SNAP_M = 6.0                           # join street vertices closer than this
T_MAX = 60                             # minutes
W, H, DPI = 1080, 1080, 100            # square 1080x1080 (use 1080, 1350 for 4:5 portrait)
FPS, SECONDS, HOLD = 30, 18, 2
if os.environ.get("QUICK"):
    FPS, SECONDS, HOLD = 8, 2, 0
BPM = 60                               # pulse of the origin marker (tango beat)
AUTHOR = "Sara AHARON"
AUDIO = "la_cumparsita.mp3"

BG, TXT, MUTED = "#0b0b1e", "white", "#8a93b0"
CMAP = LinearSegmentedColormap.from_list(
    "tango", ["#00f0ff", "#5b8cff", "#b44cff", "#ff2e97", "#ffb347"])
LINE_COL = {"A": "#18c1e8", "B": "#ff3b3b", "C": "#2a6bff", "D": "#2ecc71",
            "E": "#a855f7", "H": "#ffd400"}

# ---------------- helpers ----------------
LAT0, LON0 = ORIGIN
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574.0

def to_xy(lon, lat):
    return (np.asarray(lon) - LON0) * KX, (np.asarray(lat) - LAT0) * KY

def need(path, url):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}\nDownload it from {url} (GeoJSON) and save it next to the script.")

def polylines(path):
    gj = json.load(open(path, encoding="utf-8"))
    out = []
    for f in gj["features"]:
        g = f.get("geometry")
        if not g:
            continue
        if g["type"] == "LineString":
            parts = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            parts = g["coordinates"]
        else:
            continue
        for p in parts:
            if len(p) >= 2:
                out.append([(c[0], c[1]) for c in p])
    return out

# ---------------- street graph ----------------
need(STREETS, "https://data.buenosaires.gob.ar/dataset/calles")
print("streets...")
pl = polylines(STREETS)
if abs(pl[0][0][0]) > 180:
    raise SystemExit("Streets are not in lon/lat (EPSG:4326). Re-export as GeoJSON WGS84.")
keep = []
for p in pl:
    a = np.array(p)
    x, y = to_xy(a[:, 0], a[:, 1])
    if np.min(np.hypot(x, y)) < RADIUS:
        keep.append(p)
print("street polylines:", len(keep))

node_id, coords = {}, []
def nid(c):
    k = (round(c[0], 5), round(c[1], 5))
    if k not in node_id:
        node_id[k] = len(coords)
        coords.append(k)
    return node_id[k]

poly_ids = []
for p in keep:
    ids = [nid(c) for c in p]
    ids = [a for i, a in enumerate(ids) if i == 0 or a != ids[i - 1]]
    if len(ids) >= 2:
        poly_ids.append(ids)
coords = np.array(coords)
X, Y = to_xy(coords[:, 0], coords[:, 1])
XY = np.column_stack([X, Y])

Gw = nx.Graph()
for ids in poly_ids:
    for a, b in zip(ids, ids[1:]):
        w = float(np.hypot(*(XY[a] - XY[b]))) / WALK_MS
        if not Gw.has_edge(a, b) or Gw[a][b]["w"] > w:
            Gw.add_edge(a, b, w=w)
tree = cKDTree(XY)
for a, b in tree.query_pairs(SNAP_M):
    if not Gw.has_edge(a, b):
        Gw.add_edge(a, b, w=float(np.hypot(*(XY[a] - XY[b]))) / WALK_MS)
comp = max(nx.connected_components(Gw), key=len)
print(f"nodes {Gw.number_of_nodes()} | largest component {len(comp)/Gw.number_of_nodes():.0%}")
origin = int(tree.query([0, 0])[1])

# ---------------- subte ----------------
need(STATIONS, "https://data.buenosaires.gob.ar/dataset/subte-estaciones")
gj = json.load(open(STATIONS, encoding="utf-8"))
lines = {}
for f in gj["features"]:
    pr = f["properties"]
    s = re.sub(r"L[IÍ]NEA", "", str(pr.get("linea", pr.get("LINEA", ""))).upper())
    m = re.search(r"\b([A-H])\b", s)
    if not m or not f.get("geometry"):
        continue
    lon, lat = f["geometry"]["coordinates"][:2]
    lines.setdefault(m.group(1), []).append((lon, lat, pr.get("estacion", "")))
station_nodes = {}
for k, st in lines.items():
    a = np.array([to_xy(s[0], s[1]) for s in st])
    c = a - a.mean(0)
    ax_ = np.linalg.svd(c, full_matrices=False)[2][0]     # main axis: order stations along the line
    st = [st[i] for i in np.argsort(c @ ax_)]
    print(f"line {k}: {len(st)} stations  {st[0][2]} -> {st[-1][2]}")
    station_nodes[k] = st
if not station_nodes:
    raise SystemExit("No subte lines parsed from the stations file (check the 'linea' field).")

Gs = Gw.copy()
sxy = {}
for k, st in station_nodes.items():
    prev = None
    for i, (lon, lat, nm) in enumerate(st):
        sid = f"S{k}{i}"
        x, y = to_xy(lon, lat)
        sxy[sid] = (k, lon, lat)
        Gs.add_edge(sid, int(tree.query([x, y])[1]), w=ACCESS_S)
        if prev:
            px, py = to_xy(prev[1], prev[2])
            Gs.add_edge(prev[0], sid, w=float(np.hypot(x - px, y - py)) * TRACK_FACTOR / SUBTE_MS + DWELL_S)
        prev = (sid, lon, lat)

print("dijkstra...")
t_walk = nx.single_source_dijkstra_path_length(Gw, origin, cutoff=T_MAX * 60, weight="w")
t_all = nx.single_source_dijkstra_path_length(Gs, origin, cutoff=T_MAX * 60, weight="w")

# ---------------- per-block geometry ----------------
segs, te, tw, ln = [], [], [], []
for ids in poly_ids:
    segs.append(coords[ids])
    te.append(max(t_all.get(i, 1e9) for i in ids) / 60)
    tw.append(max(t_walk.get(i, 1e9) for i in ids) / 60)
    p = XY[ids]
    ln.append(float(np.sum(np.hypot(*np.diff(p, axis=0).T))))
te, tw, ln = map(np.array, (te, tw, ln))
vis = te <= T_MAX
segs_v = [s for s, v in zip(segs, vis) if v]
te_v, ln_v = te[vis], ln[vis]

def km_reached(T):
    return ln_v[te_v <= T].sum() / 1000

def km_walk(T):
    return ln[tw <= T].sum() / 1000

sub_segs, st_pts = [], []
for k, st in station_nodes.items():
    for i, (lon, lat, nm) in enumerate(st):
        sid = f"S{k}{i}"
        if sid in t_all:
            st_pts.append((k, lon, lat, t_all[sid] / 60))
        if i and f"S{k}{i-1}" in t_all and sid in t_all:
            pl_ = st[i - 1]
            sub_segs.append((k, [(pl_[0], pl_[1]), (lon, lat)],
                             max(t_all[sid], t_all[f"S{k}{i-1}"]) / 60))

# ---------------- figure (all text laid out in pixels) ----------------
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
MX, MTOP, MBOT = 30, 195, 165                    # map margins in px
AXW, AXH = W - 2 * MX, H - MTOP - MBOT
ax = fig.add_axes([MX / W, MBOT / H, AXW / W, AXH / H])
ax.set_facecolor(BG)
ax.axis("off")

lc = LineCollection(segs_v, linewidths=0.6)
ax.add_collection(lc)
sub_lc = LineCollection([s_[1] for s_ in sub_segs], linewidths=3.2, zorder=4)
ax.add_collection(sub_lc)
st_sc = ax.scatter([p_[1] for p_ in st_pts], [p_[2] for p_ in st_pts], s=14, zorder=5)
ax.scatter([LON0], [LAT0], s=60, c="white", zorder=6)
halo = ax.scatter([LON0], [LAT0], s=60, facecolors="none", edgecolors="white", lw=1.2, zorder=6)

# centre the view on what is actually reached (not on the origin)
allx = np.concatenate([g[:, 0] for g in segs_v])
ally = np.concatenate([g[:, 1] for g in segs_v])
x0, x1 = np.percentile(allx, [0.3, 99.7])
y0, y1 = np.percentile(ally, [0.3, 99.7])
scale = max((x1 - x0) * KX / AXW, (y1 - y0) * KY / AXH) * 1.04     # m per px
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
ax.set_xlim(cx - scale * AXW / 2 / KX, cx + scale * AXW / 2 / KX)
ax.set_ylim(cy - scale * AXH / 2 / KY, cy + scale * AXH / 2 / KY)

# overlay axes in pixel coordinates (y points down)
ov = fig.add_axes([0, 0, 1, 1])
ov.axis("off")
ov.patch.set_alpha(0)
ov.text(60, 38, "Buenos Aires", color=TXT, fontsize=26, fontweight="bold", va="top")
ov.text(60, 90, "Subte + walk: how far from Plaza de Mayo?", color="#ff2e97", fontsize=14, va="top")
clock = ov.text(W - 60, 100, "", color=TXT, fontsize=30, fontweight="bold", ha="right", va="center")
stat = ov.text(60, 135, "", color="#00f0ff", fontsize=12, va="top", linespacing=1.3)

# legend strip: subte line colours + walking-time ramp
LY = H - 138
ov.text(60, LY, "Subte", color=MUTED, fontsize=10, va="center")
lx = 125
for k in sorted(station_nodes):
    ov.plot([lx, lx + 28], [LY, LY], color=LINE_COL.get(k, "white"), lw=4, solid_capstyle="round")
    ov.text(lx + 36, LY, k, color=TXT, fontsize=11, fontweight="bold", va="center")
    lx += 66
bx0 = max(lx + 40, 560)
ov.text(bx0, LY, "Walking", color=MUTED, fontsize=10, va="center")
gx0, gx1 = bx0 + 95, bx0 + 295
ov.imshow(np.linspace(0, 1, 256)[None, :], cmap=CMAP, extent=(gx0, gx1, LY + 6, LY - 6), aspect="auto")
ov.text(gx0 - 8, LY, "0", color=MUTED, fontsize=10, va="center", ha="right")
ov.text(gx1 + 8, LY, f"{T_MAX} min", color=MUTED, fontsize=10, va="center", ha="left")
ov.set_xlim(0, W)
ov.set_ylim(H, 0)

# credits: tight, larger
ov.text(60, H - 100, "Line A still runs 1913 wooden cars, older than La Cumparsita (1916).",
        color=MUTED, fontsize=11, va="top")
ov.text(60, H - 78, f"#AdventOfGIS | Door 14: Expanding Travel-Time Isochrones | {AUTHOR}",
        color=MUTED, fontsize=10, va="top")
ov.text(60, H - 58, "Data: Buenos Aires Ciudad open data (callejero, subte) | walk 4.8 km/h, subte 32 km/h + 2 min station access",
        color=MUTED, fontsize=9, va="top")

sub_t = np.array([s[2] for s in sub_segs])
sub_c = np.array([to_rgba(LINE_COL.get(s[0], "#ffffff")) for s in sub_segs])
st_t = np.array([p[3] for p in st_pts])
st_c = np.array([to_rgba(LINE_COL.get(p[0], "#ffffff")) for p in st_pts])
DIM = to_rgba("#2a2f4a", 0.9)

def draw(T):
    col = CMAP(np.clip(te_v / T_MAX, 0, 1))
    col[:, 3] = np.where(te_v <= T, 0.85, 0.0)
    if T < T_MAX:
        col[(te_v <= T) & (te_v > T - 1.5)] = to_rgba("white", 1.0)
    lc.set_color(col)
    c = sub_c.copy()
    on = sub_t <= T
    c[~on] = DIM
    sub_lc.set_color(c)
    sub_lc.set_linewidth(np.where(on, 3.2, 1.0))
    sc = st_c.copy()
    sc[st_t > T] = DIM
    st_sc.set_facecolor(sc)
    ph = (T * BPM) % 1.0
    halo.set_sizes([60 + 900 * ph])
    halo.set_alpha(1 - ph)
    clock.set_text(f"{int(T):02d} min")
    stat.set_text(f"streets reached: {km_reached(T):,.0f} km\nwalking only: {km_walk(T):,.0f} km")

n_anim, n_hold = FPS * SECONDS, FPS * HOLD
ease = lambda x: x * x * (3 - 2 * x)
Ts = [T_MAX * ease(i / (n_anim - 1)) for i in range(n_anim)] + [T_MAX] * n_hold

out = "door14_silent.mp4"
wr = FFMpegWriter(fps=FPS, codec="libx264", bitrate=8000, extra_args=["-pix_fmt", "yuv420p"])
print("rendering...")
with wr.saving(fig, out, DPI):
    for i, T in enumerate(Ts):
        draw(T)
        wr.grab_frame(facecolor=BG)
        if i % 60 == 0:
            print(f"{i}/{len(Ts)}")

if os.path.exists(AUDIO):
    dur = SECONDS + HOLD
    os.system(f'ffmpeg -y -i {out} -i {AUDIO} -t {dur} -c:v copy -c:a aac -b:a 192k '
              f'-af "afade=t=in:d=1,afade=t=out:st={dur-2}:d=2" door14.mp4')
    print("done: door14.mp4")
else:
    print(f"done: {out}  (add {AUDIO} to mux music)")
