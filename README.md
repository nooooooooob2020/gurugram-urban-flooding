# Gurugram Urban Flooding

**Terrain Mapping, NH-48 Drainage Screening, Rainfall Reconstruction and Surface-Flow Modelling**

*MIR Lab | Project Course — Indian Institute of Technology Gandhinagar*  
**Authors:** Nidhi Ramteke (24110221), Sayeed Ibrahim (24110320)

---

## Overview

This repository brings together the final project report, terrain-processing outputs, drainage-screening scripts, and exploratory surface-flow / web-dashboard prototypes developed to study urban waterlogging sensitivity in Gurugram, with a focused corridor investigation along **NH-48** (Narsinghpur, Gadauli, Hero Honda Chowk, and Badshahpur Leg 3).

Rather than claiming a calibrated street-level hydraulic forecast, the study evaluates how **DEM selection**, **outlet definition**, and **within-storm rainfall timing** change inferred drainage pathways and simulated surface-water footprints when engineered storm-drain geometry and local sub-hourly gauge observations are incomplete.

> 📄 **Full Project Report:** [`report/Gurugram_Urban_Flooding_Report.docx`](report/Gurugram_Urban_Flooding_Report.docx)

---

## Key Findings

1. **Terrain & Routing Sensitivity (30 m EGM96 Grid):**
   - Three elevation products—**SRTM GL1** (Feb 2000), **ALOS AW3D30** (2006–2011), and **Copernicus GLO-30** (2011–2014)—were harmonised to a common 30 m grid (`EPSG:32643`, WGS 84 / UTM Zone 43N; `1,125 × 1,109` cells) and `EGM96` vertical datum across the `298.274 km²` GMDA municipal boundary (`331,420` cells).
   - At the Gadauli shared outlet cell, upslope contributing area varied from `0.0702 km²` (Copernicus) and `0.0549 km²` (ALOS) to `0.0009 km²` (SRTM), and jumped to `2.8332 km²` under SRTM's independent 150 m snap.
   - Across `126` sampled stations along `3.75 km` of Badshahpur Leg 3, median local-maxima contributing areas were `0.4851 km²` (Copernicus), `0.0306 km²` (ALOS), and `0.0360 km²` (SRTM).

2. **Rainfall Reconstruction Discrepancies (2025 Events):**
   - Gridded estimates (ERA5, ECMWF IFS, GPM IMERG) substantially underestimated or differed from reported event totals for **1 September 2025** (`>100 mm` advisory vs. `4.8 mm` ERA5 / `10.3 mm` IFS) and **9–10 July 2025** (`133 mm` in `12 h`, including `103 mm` in `90 min` vs. `24.0 mm` ERA5 / `3.7 mm` IFS / `58.4 mm` IMERG west).

3. **120 m Surface-Flow Timing Sensitivity (July 2025 Benchmark):**
   - Across `12` Copernicus simulations (`4` rainfall profiles × `3` infiltration rates) using a four-neighbour Manning-type diffusive flux (`n = 0.05`, `Δt_max = 20 s`), holding total rainfall at `133 mm` with `8 mm/h` infiltration produced `39.0 km²` reaching `≥ 5 cm` under uniform rainfall versus `113.6 km²` under the advisory-burst profile (`~2.9×` difference).
   - Narsinghpur was spatially matched within `120 m` in `11 of 12` runs, whereas Rajiv Chowk was not matched at `120 m`.

4. **Scope & Audit of Earlier Exploratory Outputs:**
   - As documented in Section 8.3 of the report, the interactive Leaflet dashboard and earlier ML experiments (`scripts/`, `webapp/`, and [`docs/RESEARCH_CASE_STUDY.md`](docs/RESEARCH_CASE_STUDY.md)) were trained on heuristic depth formulas and demonstration layers and should be interpreted as exploratory prototypes rather than validated flood predictions.

---

## Repository Structure

```text
gurugram-urban-flooding/
├── README.md
├── requirements.txt
├── run_webapp.bat                 # Windows launcher for the exploratory Leaflet viewer
├── report/
│   └── Gurugram_Urban_Flooding_Report.docx
├── docs/
│   ├── RESEARCH_CASE_STUDY.md     # Earlier exploratory prototype notes (see Report §8.3)
│   └── DEM_comparison.png         # Three-DEM municipal elevation comparison visual
├── dem_compilation/               # Harmonised 30 m DEM pipeline & provenance (ref: Sayeed-06/gurrugram_dem_data)
│   ├── boundary/                  # GMDA municipal boundary GeoJSON
│   ├── metadata/                  # Checksums, validation logs, source XMLs & inventories
│   ├── processed/                 # City & 5 km-buffer EGM96 GeoTIFFs, quality masks & geoid offset
│   └── scripts/                   # download.py, process.py, package.py
├── data/                          # Derived GeoTIFFs used by the exploratory routing & flood scripts
├── scripts/                       # GIS routing, stream hierarchy, runoff & exploratory ML scripts
└── webapp/                        # Interactive Leaflet map viewer and GeoJSON/PNG overlay assets
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Launch the Exploratory Leaflet Dashboard

On Windows, run `run_webapp.bat`, or serve `webapp/` locally:

```bash
python -m http.server 8000 --directory webapp
```

Then open `http://localhost:8000/map.html` in your browser.

---

## Data Attribution & Related Repository

- **DEM Compilation Upstream Reference:** [`Sayeed-06/gurrugram_dem_data`](https://github.com/Sayeed-06/gurrugram_dem_data)
- **SRTM GL1:** NASA/USGS via OpenTopography.
- **ALOS World 3D-30m (AW3D30):** JAXA.
- **Copernicus GLO-30:** Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
- **Municipal Boundary & Waterlogging References:** Gurugram Metropolitan Development Authority (GMDA).
