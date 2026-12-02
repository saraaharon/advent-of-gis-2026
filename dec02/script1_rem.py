"""
Danube REM at Vienna, fully from Google Earth Engine (no files needed).
pip install earthengine-api requests rasterio scipy matplotlib numpy
First time only: run  earthengine authenticate  in the terminal.
"""
import io, zipfile, requests, numpy as np, rasterio, ee
from rasterio.io import MemoryFile
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

PROJECT = "YOUR-GEE-CLOUD-PROJECT"          # <-- put your GEE project id here
AOI = [16.20, 48.10, 16.65, 48.32]          # lon/lat box: Vienna Danube reach
WATER_OCC = 50                              # % occurrence to count as river
MIN_PX = 1000                               # drop tiny ponds (30 m pixels)
VMAX, ZOOM = 8, 3                           # colour stretch (m), smoothing upscale

ee.Initialize(project=PROJECT)
aoi = ee.Geometry.Rectangle(AOI)

dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().toFloat().rename("dem")
occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toFloat().rename("occ")
img = dem.addBands(occ).clip(aoi)

url = img.getDownloadURL({"region": aoi, "scale": 30, "crs": "EPSG:32633",
                          "format": "GEO_TIFF"})
raw = requests.get(url, timeout=300).content
if raw[:2] == b"PK":                         # zipped -> merge band files
    z = zipfile.ZipFile(io.BytesIO(raw))
    arrs = {}
    for n in z.namelist():
        if n.endswith(".tif"):
            with MemoryFile(z.read(n)) as mf, mf.open() as s:
                arrs[n.split(".")[-2]] = s.read(1); prof = s.profile
    d, o = arrs["dem"], arrs["occ"]
else:
    with MemoryFile(raw) as mf, mf.open() as s:
        d, o = s.read(1), s.read(2); prof = s.profile
d = np.where(np.isfinite(d), d, np.nan)

# ---- river mask: all large bodies of permanent water (keeps river gaps filled)
water = o >= WATER_OCC
lab, n = ndi.label(water)
if n == 0:
    raise SystemExit("No water found - check AOI / WATER_OCC")
sizes = ndi.sum(water, lab, range(1, n + 1))
water = np.isin(lab, 1 + np.where(sizes >= MIN_PX)[0])

# ---- water-surface height = DEM of the nearest river pixel, then smoothed
dist, (iy, ix) = ndi.distance_transform_edt(~water, return_indices=True)
ws = d[iy, ix]
ws = ndi.gaussian_filter(np.nan_to_num(ws, nan=np.nanmedian(ws)), 4)

rem = d - ws                                  # metres above the river
rem = np.nan_to_num(rem, nan=VMAX).clip(0, None)
rem = ndi.zoom(rem, ZOOM, order=3).clip(0, None)   # smooth for video

# ---- save GeoTIFF (30 m grid) + bright-blue PNG
prof.update(count=1, dtype="float32")
with rasterio.open("rem_gee.tif", "w", **prof) as dst:
    dst.write(ndi.zoom(rem, 1 / ZOOM, order=1).astype("float32"), 1)

cmap = LinearSegmentedColormap.from_list(
    "danube", ["#f2fdff", "#9be9ff", "#22d3ee", "#1d6fe0", "#0b2a8f", "#020b2b"])
norm = PowerNorm(gamma=0.5, vmin=0, vmax=VMAX, clip=True)
plt.imsave("rem_gee.png", cmap(norm(rem)))
print("done: rem_gee.png, rem_gee.tif")
