<div align="center">
  <h1>#AdventOfGIS 2026</h1>
  <p>
    <strong>24 days of mystery spatial experiments, Earth Observation signals, and animated Python cartography.</strong>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.14" />
    <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
    <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white" alt="Matplotlib" />
    <img src="https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" alt="FFmpeg" />
  </p>
</div>

---

## 🌌 Overview

This repository holds the Python scripts created for **#AdventOfGIS 2026** (`DEC 01` – `DEC 24`).

Following `#30DayMapChallenge`, this 24-day series uses a synthwave visual palette (`#0B0714`, `#120B22`, `#241848`, cyan, pink, purple, and amber) to explore radar anomalies, spatial signals, and creative geospatial scripts. Scripts focus on core logic and rendering so users can plug in their own datasets and paths.

---

## 🛠️ Tech Stack & Libraries

- **Numerical & Array Processing:** `numpy`, `scipy`, `pandas`
- **Geospatial & Earth Observation:** `geopandas`, `rasterio`, `earthengine-api` (as needed per script)
- **Animation & Media Export:** `matplotlib`, `imageio`, `imageio-ffmpeg`

---

## 🗂️ Advent Schedule (`DEC 01` – `DEC 24`)

| Date | Status | Topic & Notes | Core Stack | Script Folder |
| :--- | :--- | :--- | :--- | :--- |
| **DEC 01** | Open | SAR Backscatter & Shift | `numpy`, `matplotlib`, `imageio-ffmpeg` | [`/dec01`](./dec01) |
| **DEC 02** | Open | Change Swipe | `earthengine-api`, `rasterio`, `scipy`, `numpy`, `matplotlib` | [`/dec02`](./dec02) |
| **DEC 03** | Open | Spectral Signature Curve | `earthengine-api`, `requests`, `matplotlib`, `deck.gl` | [`/dec03`](./dec03) |
| **DEC 04** | Open | Cadastral / Parcel Mesh| `geopandas`, `osmnx`, `shapely`, `matplotlib`, `numpy`, `ffmpeg` | [`/dec04`](./dec04) |
| **DEC 05** | Open | Origin-Destination Flow Arcs| `geopandas`, `pandas`, `pyproj`, `matplotlib`, `numpy`, `ffmpeg` | [`/dec05`](./dec05) |
| **DEC 06** | Open | Topographic Contours | `rasterio`, `scipy`, `pyproj`, `matplotlib`, `numpy`, `ffmpeg` | [`/dec06`](./dec06) |
| **DEC 07** | Open |  Bathymetry & Sonar Sweep | `numpy`, `scipy`, `matplotlib`, `xarray`, `rasterio`, `ffmpeg` | [`/dec07`](./dec07) |
| **DEC 08** | Open | Kernel Density Hotspot | `numpy`, `scipy`, `matplotlib`, `contourpy`, `pandas`, `pyproj`, `geopandas`, `osmnx`, `ffmpeg` | [`/dec08`](./dec08) |
| **DEC 09** | Open | Warped Map Graticule  | `numpy`, `scipy`, `matplotlib`, `rasterio`, `ffmpeg` | [`/dec09`](./dec09) |
| **DEC 10** | Open | NDVI / Spectral Raster Ramp | `numpy`, `scipy`, `matplotlib`, `rasterio`, `ffmpeg` | [`/dec10`](./dec10) |
| **DEC 11** | Open | Cumulative Fire Perimeter | `numpy`, `scipy`, `matplotlib`, `ffmpeg` | [`/dec11`](./dec11) |
| **DEC 12** | Open | Satellite Orbit & Graticule Globe | `numpy`, `matplotlib`, `ffmpeg` | [`/dec12`](./dec12) |
| **DEC 13** | Open | Wind / Aspect Rose | `numpy`, `matplotlib`, `ffmpeg` | [`/dec13`](./dec13) |
| **DEC 14** | Open | Expanding Travel-Time Isochrones | `numpy`, `scipy`, `networkx`, `matplotlib`, `ffmpeg` | [`/dec14`](./dec14) |
| **DEC 15** | Open | LiDAR Scanline Transect | `numpy`, `scipy`, `matplotlib`, `laspy`, `ffmpeg` | [`/dec15`](./dec15) |
| **DEC 16** | Open | Voronoi Tessellation (Giant's Causeway) | `numpy`, `scipy`, `matplotlib`, `ffmpeg` | [`/dec16`](./dec16) |
| **DEC 17** | Open | Dendritic Drainage Network (Ganges–Brahmaputra) | `numpy`, `scipy`, `matplotlib`, `ffmpeg` | [`/dec17`](./dec17) |
| **DEC 18** | Open | Satellite Ground-Track Swath (Baikonur Steppe) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec18`](./dec18) |
| **DEC 19** | Open | Elevation Transect Profile (Denali, Alaska) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec19`](./dec19) |
| **DEC 20** | Open | Seasonal Phenology Bars (Kyoto Cherry Blossoms) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec20`](./dec20) |
| **DEC 21** | Open | Spatial Scatter & Trendline (Mauna Loa CO2) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec21`](./dec21) |
| **DEC 22** | Open | Location Pin & Ground Ripples (San Francisco 1906) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec22`](./dec22) |
| **DEC 23** | Open | Compass Rose & Swinging Needle (Magnetic North Pole) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec23`](./dec23) |
| **DEC 24** | Open | Santa Tracker Route & Waypoints (23 Stops -> Focșani) | `numpy`, `matplotlib`, `ffmpeg` | [`/dec24`](./dec24) |

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/saraaharon/advent-of-gis-2026.git](https://github.com/saraaharon/advent-of-gis-2026.git)
   cd advent-of-gis-2026
