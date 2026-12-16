# Gurugram Urban Flooding

**Terrain Mapping, NH-48 Drainage Screening, Rainfall Reconstruction and Surface-Flow Modelling**

*MIR Lab | Project Course — Indian Institute of Technology Gandhinagar*  
**Submitted by:** Nidhi Ramteke (24110221) & Sayeed Ibrahim (24110320)

---

## Project Report

The complete 24-page project report is available in [`report/Gurugram_Urban_Flooding_Report.docx`](report/Gurugram_Urban_Flooding_Report.docx).

### Summary of Findings

- **Terrain & Vertical Datum Harmonisation:** Three global DEMs—**SRTM GL1** (Feb 2000), **ALOS AW3D30** (2006–2011), and **Copernicus GLO-30** (2011–2014)—were aligned onto a common `30 m` grid (`EPSG:32643`, WGS 84 / UTM Zone 43N; `1,125 × 1,109` cells) and converted to the `EGM96` vertical reference across the `298.274 km²` GMDA municipal reporting boundary (`331,420` cells).
- **NH-48 & Badshahpur Leg 3 Drainage Screening:** At the Gadauli shared outlet cell, upslope contributing area varied from `0.0702 km²` (Copernicus) and `0.0549 km²` (ALOS) to `0.0009 km²` (SRTM), and reached `2.8332 km²` under SRTM's independent `150 m` snap. Across `126` sampled stations along `3.75 km` of Badshahpur Leg 3, median local-maxima contributing areas were `0.4851 km²` (Copernicus), `0.0306 km²` (ALOS), and `0.0360 km²` (SRTM).
- **2025 Rainfall Reconstruction:** Reported totals for **1 September 2025** (`>100 mm` district advisory) and **9–10 July 2025** (`133 mm` in `12 h`, including `103 mm` in `90 min`) differed substantially from gridded products (ERA5, ECMWF IFS, and GPM IMERG).
- **120 m Surface-Flow Sensitivity:** Across `12` Copernicus simulations (`4` rainfall profiles × `3` infiltration rates) using a four-neighbour Manning-type diffusive flux (`n = 0.05`, `Δt_max = 20 s`), holding total rainfall at `133 mm` with `8 mm/h` infiltration yielded a municipal area reaching `≥ 5 cm` from `39.0 km²` (uniform rainfall) to `113.6 km²` (advisory burst). Narsinghpur matched within `120 m` in `11 of 12` runs, while Rajiv Chowk was not matched at `120 m`.

---

## Repository Contents

```text
gurugram-urban-flooding/
├── README.md
├── requirements.txt
├── report/
│   └── Gurugram_Urban_Flooding_Report.docx   # Final 24-page IITGN MIR Lab report
├── docs/
│   └── DEM_comparison.png                    # Three-DEM municipal elevation comparison
└── dem_compilation/                          # Harmonised 30 m DEM data & processing pipeline
    ├── boundary/                             # GMDA municipal reporting polygon (mcg_boundary.geojson)
    ├── metadata/                             # Checksums, validation logs, source XMLs & inventories
    ├── processed/                            # City & 5 km-buffer EGM96 GeoTIFFs, masks & geoid offset
    └── scripts/                              # DEM download, reprojection/geoid conversion & packaging
```

---

## DEM Pipeline Setup

To install the Python dependencies for the DEM processing scripts under `dem_compilation/scripts/`:

```bash
pip install -r requirements.txt
```

---

## Data Attribution & Upstream Reference

- **Joint DEM Compilation Reference:** [`Sayeed-06/gurrugram_dem_data`](https://github.com/Sayeed-06/gurrugram_dem_data)
- **SRTM GL1:** NASA/USGS via OpenTopography.
- **ALOS World 3D-30m (AW3D30):** JAXA.
- **Copernicus GLO-30:** Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
- **Municipal Boundary & Waterlogging References:** Gurugram Metropolitan Development Authority (GMDA).
