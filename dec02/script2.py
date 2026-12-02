"""
rem_today.png v2: today's Danube glowing over blue hillshade + built-up areas.
Same AOI / grid / size as rem_gee.png so the slider lines up.
Data: Copernicus GLO-30, JRC Global Surface Water, ESA WorldCover v200 (2021).
"""
import io, zipfile, requests, numpy as np, ee
from rasterio.io import MemoryFile
from scipy import ndimage as ndi
import matplotlib.pyplot as plt

PROJECT = "YOUR-GEE-CLOUD-PROJECT"          # <-- same as before
AOI = [16.20, 48.10, 16.65, 48.32]
WATER_OCC, ZOOM, MIN_PX = 50, 3, 2500       # MIN_PX: lower it to keep lakes like Alte Donau

ee.Initialize(project=PROJECT)
aoi = ee.Geometry.Rectangle(AOI)
dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().toFloat().rename("dem")
occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toFloat().rename("occ")
wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
frac = (wc.eq(80).toFloat().addBands(wc.eq(50).toFloat()).rename(["wc", "bu"])
        .reduceResolution(ee.Reducer.mean(), bestEffort=True, maxPixels=1024)
        .reproject(crs="EPSG:32633", scale=30))
img = dem.addBands(occ).addBands(frac).clip(aoi)

url = img.getDownloadURL({"region": aoi, "scale": 30, "crs": "EPSG:32633", "format": "GEO_TIFF"})
raw = requests.get(url, timeout=300).content
if raw[:2] == b"PK":
    z = zipfile.ZipFile(io.BytesIO(raw)); a = {}
    for n in z.namelist():
        if n.endswith(".tif"):
            with MemoryFile(z.read(n)) as mf, mf.open() as s:
                a[n.split(".")[-2]] = s.read(1)
    d, o, wf, bu = a["dem"], a["occ"], a["wc"], a["bu"]
else:
    with MemoryFile(raw) as mf, mf.open() as s:
        d, o, wf, bu = s.read(1), s.read(2), s.read(3), s.read(4)

# ---- river mask: JRC OR WorldCover water, big bodies only
water = (o >= WATER_OCC) | (wf >= 0.4)
lab, n = ndi.label(water)
sizes = ndi.sum(water, lab, range(1, n + 1))
m = np.isin(lab, 1 + np.where(sizes >= MIN_PX)[0])
holes, nh = ndi.label(~m)                                    # fill tiny holes, keep islands
if nh:
    hs = ndi.sum(~m, holes, range(1, nh + 1))
    m = m | np.isin(holes, 1 + np.where(hs < 40)[0])
m = ndi.binary_opening(m, iterations=1).astype(float)
core = np.clip((ndi.zoom(ndi.gaussian_filter(m, 0.8), ZOOM, order=3) - 0.35) / 0.3, 0, 1)
glow = np.clip(ndi.gaussian_filter(core, 10) * 1.4 + ndi.gaussian_filter(core, 35) * 0.6, 0, 1)

# ---- background: hillshade (light from NW) + built-up areas
dz = ndi.gaussian_filter(np.nan_to_num(d, nan=float(np.nanmedian(d))), 1)
gy, gx = np.gradient(dz, 30)
shade = np.clip(0.5 + 8 * (gx + gy) / 1.414, 0, 1)
hill = np.clip(ndi.zoom(shade, ZOOM, order=3), 0, 1)
city = np.clip(ndi.zoom(np.nan_to_num(bu), ZOOM, order=1), 0, 1)

hexc = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
bg, terr, ice, cyan, pale = map(hexc, ["#020b2b", "#0b2a8f", "#7cc4ff", "#22d3ee", "#f2fdff"])

out = bg + (terr - bg) * (0.12 + 0.38 * hill)[..., None]
a = (city ** 0.8 * 0.85)[..., None]
out = out + (ice * (0.5 + 0.5 * hill)[..., None] - out) * a
out = out + (cyan - out) * glow[..., None]
out = out + (pale - out) * core[..., None]
plt.imsave("rem_today.png", np.clip(out, 0, 1))
print("done: rem_today.png", out.shape[:2])
