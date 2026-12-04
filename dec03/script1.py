"""
Door 3 | Spectral Signature Curve | Prague | River to river (Danube to Vltava)
GEE export: Sentinel-2 basemap PNG + spectral signatures JSON + water polygons GeoJSON

Outputs (./door03_data/):
  prague_s2_rgb.png     true-colour summer composite (for deck.gl BitmapLayer)
  spectra.json          12-band reflectance curves for Danube + Vltava + 3 land pixels
  water.geojson         water polygons (Vltava ribbon / extrusion)
"""
import json
import os

import ee
import requests

PROJECT = "YOUR-GEE-PROJECT"
OUT = "door03_data"
os.makedirs(OUT, exist_ok=True)

try:
    ee.Initialize(project=PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT)

# ------------------------------------------------------------------ AOI
# Prague (lon_min, lat_min, lon_max, lat_max) -> use the same bounds in deck.gl BitmapLayer
BOUNDS = [14.30, 49.98, 14.60, 50.15]
aoi = ee.Geometry.Rectangle(BOUNDS, proj="EPSG:4326", geodesic=False)

# ------------------------------------------------------------------ Sentinel-2 composite
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
WAVELENGTHS = [443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1610, 2190]  # nm


def mask_scl(img):
    scl = img.select("SCL")
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    return img.updateMask(bad.Not())


def build_composite(start, end):
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        .map(mask_scl)
    )
    print("S2 scenes:", col.size().getInfo())
    return col.select(BANDS).median().divide(10000).clip(aoi)


comp = build_composite("2025-06-01", "2025-08-31")  # summer 2025
ndwi = comp.normalizedDifference(["B3", "B8"]).rename("NDWI")
ndvi = comp.normalizedDifference(["B8", "B4"]).rename("NDVI")

# ------------------------------------------------------------------ 1) basemap PNG
rgb = comp.visualize(bands=["B4", "B3", "B2"], min=0.02, max=0.26, gamma=1.15)
url = rgb.getThumbURL({"region": aoi, "dimensions": 2400, "crs": "EPSG:4326", "format": "png"})
with open(f"{OUT}/prague_s2_rgb.png", "wb") as f:
    f.write(requests.get(url, timeout=300).content)
print("saved basemap PNG")

# ------------------------------------------------------------------ 2) spectral signatures
# name, lon, lat, buffer (m), mask kind
# !! Eyeball these in the Code Editor / QGIS before using. The Danube point especially
#    (NDWI mask keeps only water pixels inside the buffer).
POINTS = [
    ("Danube (Vienna)",  16.4140, 48.2310, 500, "water"),
    ("Vltava (Prague)",  14.4112, 50.0865, 150, "water"),
    ("Letna park",       14.4254, 50.0968, 150, "veg"),
    ("Old Town roofs",   14.4213, 50.0875, 100, "urban"),
    ("Petrin forest",    14.3955, 50.0833, 200, "veg"),
]


def masked(kind):
    if kind == "water":
        return comp.updateMask(ndwi.gt(0.2))
    if kind == "veg":
        return comp.updateMask(ndvi.gt(0.6))
    return comp.updateMask(ndvi.lt(0.15).And(ndwi.lt(-0.1)))  # urban / roofs


# the Danube point is in Vienna, so it needs its own composite
aoi_vienna = ee.Geometry.Rectangle([16.30, 48.15, 16.55, 48.30])
col_v = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(aoi_vienna)
    .filterDate("2025-06-01", "2025-08-31")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
    .map(mask_scl)
)
comp_v = col_v.select(BANDS).median().divide(10000)
ndwi_v = comp_v.normalizedDifference(["B3", "B8"])

spectra = []
for name, lon, lat, buf, kind in POINTS:
    geom = ee.Geometry.Point([lon, lat]).buffer(buf)
    if name.startswith("Danube"):
        img = comp_v.updateMask(ndwi_v.gt(0.2))
    else:
        img = masked(kind)
    vals = img.reduceRegion(ee.Reducer.median(), geom, 10, maxPixels=1e8).getInfo()
    curve = [vals.get(b) for b in BANDS]
    spectra.append({"name": name, "lon": lon, "lat": lat, "kind": kind, "reflectance": curve})
    print(name, [round(v, 3) if v is not None else None for v in curve])

with open(f"{OUT}/spectra.json", "w") as f:
    json.dump({"bands": BANDS, "wavelengths_nm": WAVELENGTHS, "samples": spectra}, f, indent=2)
print("saved spectra.json")

# ------------------------------------------------------------------ 3) water polygons
water = ndwi.gt(0.1).selfMask()
water = water.updateMask(water.connectedPixelCount(200, True).gt(120))  # drop speckle/ponds
vec = water.reduceToVectors(
    geometry=aoi, scale=10, geometryType="polygon", maxPixels=1e10, bestEffort=True
)
vec = vec.map(lambda ft: ft.simplify(8))
gj_url = vec.getDownloadURL("geojson")
with open(f"{OUT}/water.geojson", "wb") as f:
    f.write(requests.get(gj_url, timeout=300).content)
print("saved water.geojson")

print("\nBounds for deck.gl BitmapLayer:", BOUNDS)
