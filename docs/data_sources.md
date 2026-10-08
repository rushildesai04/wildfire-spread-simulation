# Data sources

Status as of 2026-10-08. "Verified" means checked against the live service or official
documentation on that date, by the method stated. Re-verify anything marked [VERIFY].

Every provider sets `TemporalInfo` for its layers and drops data not admissible at
`as_of` before the scene's own check (see [TECHNICAL_ARCHITECTURE.md](TECHNICAL_ARCHITECTURE.md), section 4.4).

## Summary

| Provider key | Modality | Dataset | Auth | Native resolution | Time semantics |
|---|---|---|---|---|---|
| `sentinel2_earthsearch` | optical | Sentinel-2 L2A C1 | none | 10/20/60 m, ~5 d | observation, +24 h assumed latency |
| `landsat_c2l2_planetary` | optical + thermal (LST) | Landsat 8/9 C2 L2 | none | 30 m (ST 100 m resampled to 30 m), 8-16 d | observation, +7 d assumed latency |
| `copernicus_dem_earthsearch` | terrain | Copernicus DEM GLO-30 | none | 30 m | static invariant |
| `usgs_3dep_planetary` | terrain (US) | USGS 3DEP seamless DTM | none | 10 m or 30 m | static invariant |
| `landfire_lfps` | fuels, canopy, vegetation | LANDFIRE (LFPS API) | **LANDFIRE_EMAIL** | 30 m | static versioned (condition vs release date) |
| `hrrr_aws` | weather forecast + soil moisture | HRRR v4 CONUS (wrfsfc, wrfprs) | none | 3 km, hourly | forecast, issued ≤ as_of |
| `gridmet` | daily weather + dead fuel moisture | gridMET | none | ~4 km, daily | observation, day = 07Z-07Z, +24 h latency |
| `goes_fdc` | geostationary thermal fire | GOES-16/17/18 ABI FDC (CONUS) | none | 2 km nadir, 5 min | observation, reported creation time |
| `firms` | polar-orbiting active fire, labels | NASA FIRMS VIIRS 375 m, MODIS 1 km | **FIRMS_MAP_KEY** (API mode) | 375 m / 1 km, several passes/day | observation, +3 h latency; targets after as_of |
| `nifc_fire_history` | disturbance history | NIFC Interagency Fire Perimeter History | none | vector → grid | prior fire years only, +90 d latency |
| `wildland_almanac` | annual fuels/canopy (CA), vegetation, hydrology | Wildland Almanac – California v2026.1 (Source Cooperative) | none | 30 m, annual water years 1985–2025 | static versioned (latest complete water year before as_of) |
| `smops_soil_moisture` | satellite surface soil moisture | NOAA SMOPS CDR (CoastWatch ERDDAP `noaacwSMcdrDaily`) | none | 0.25°, daily, 2002–2022 | observation, UTC day + 24 h latency; reprocessed CDR flagged |
| `lfmc_globe` | live fuel moisture | Globe-LFMC 2.0 field samples (figshare, CC0) → inverse-distance weighting | none | sites → grid | observation, sample day + 7 d; published archive used as real-time proxy (flagged) |
| `local_raster` | anything | user GeoTIFF | n/a | as file | declared by researcher |

Derived (pipeline `derived:` block): `slope`, `aspect` (Horn 1981) from any metric elevation layer.
Tool: `python -m wildfire.data fire-catalog` builds dataset configs from the NIFC WFIGS
incident catalogue (no auth).

## Implemented providers

### Sentinel-2 L2A: `sentinel2_earthsearch`
- **Access:** Element 84 Earth Search STAC v1 `POST /v1/search`, COG assets on S3 read as windowed HTTP range requests. Verified by live search, item inspection and windowed reads.
- **Units:** uint16 DN with `raster:bands` scale 1e-4, offset -0.1, nodata 0, all read from item metadata.
- **Selection:**
  - `latest`: newest acquisition, clouds included.
  - `latest_clear` (default): newest acquisition whose clear fraction *inside the scene* (SCL) is at least `min_clear_fraction`.
  - `composite`: per-pixel most recent clear observation, plus a `<name>_age_h` layer.
  
  Rejected candidates and their clear fractions are recorded in provenance.
- **Live evidence:** for Caldor as_of 2021-08-29 the newest acquisition was 0.2 % clear (smoke classed as cloud). Earlier acquisitions were 78 %, 33 %, 95 % and 99 % clear. The composite reached 100 % valid.
- **Limitations:**
  - `available_at` is assumed (STAC `created` is the reprocessing date).
  - SCL has no smoke class.
  - Only `sentinel-2-c1-l2a` is accepted.

### Landsat 8/9 C2 L2: `landsat_c2l2_planetary`
- **Access:** Microsoft Planetary Computer STAC `landsat-c2-l2`. Assets are signed with an anonymous SAS token from `GET /api/sas/v1/token/landsat-c2-l2`. The token is never written to provenance, logs, file names or cache (tested).
- **Bands and units:**
  - Surface reflectance bands `coastal, blue, green, red, nir08, swir16, swir22`: scale 2.75e-5, offset -0.2, nodata 0.
  - Surface temperature `lwir11` (ST_B10) → `<name>_lst` in kelvin: DN × 0.00341802 + 149.
- **Cloud mask:** QA_PIXEL bits 0–5 (fill, dilated cloud, cirrus, cloud, shadow, snow), per USGS LSDS-1619.
- **Selection:** in-scene clear fraction, same rule as Sentinel-2. Landsat 7 (SLC-off) excluded by default.
- **Latency:** default 7 days, a conservative proxy. Tier-1 archive products are reprocessed later; flagged `collection2_tier1_used_as_realtime_proxy`. [VERIFY] whether a stricter value suits operational experiments.

### Copernicus DEM GLO-30: `copernicus_dem_earthsearch`
- **Access:** Earth Search `cop-dem-glo-30`. The `s3://copernicus-dem-30m/...` asset is rewritten to anonymous HTTPS (public bucket, not requester-pays).
- **Data:** float32 elevation in m, a surface model referenced to EGM2008. TanDEM-X acquisitions 2011–2015, released 2021-04-22.
- **Why it's here:** a global DEM, so held-out non-US regions use the same terrain source as training.

### USGS 3DEP: `usgs_3dep_planetary`
- **Access:** Planetary Computer `3dep-seamless`, asset `data`, `gsd` 10 or 30, signed reads.
- **Data:** bare-earth DTM (NAVD88). Better than Cop-DEM inside the US.
- **Nodata:** the source uses the float32-min sentinel (finding F-6, handled).

### LANDFIRE: `landfire_lfps`
- **Access:** LFPS asynchronous job API (verified live 2026-10-08).
  - `GET https://lfps.usgs.gov/api/products` lists products (`layerName = {version}_{acronym}`).
  - `POST /api/job/submit` takes JSON `{Layer_List, Area_of_Interest "W S E N", Email, ...}`.
  - `GET /api/job/status?JobId=` reports Pending, Executing, Succeeded or Failed, and gives an `outputFile` zip when done.
- **Output:** a single multiband int16 GeoTIFF, nodata -9999, 30 m, in a per-area NAD83 Albers projection. It is extracted with zip-slip and size checks and split per product into the cache, so a re-ingest makes no LFPS calls.
- **Auth:** LFPS requires an email with each job. It is read from `LANDFIRE_EMAIL` (a fixed variable name), sent only in the submit body, and never logged or stored (tested).
- **Products:**
  - categorical, each its own layer: FBFM40 (Scott & Burgan 40), FBFM13, EVT;
  - continuous canopy metrics in one layer: CC (%), CH (m; stored as m × 10), CBH (m; m × 10, [VERIFY] scale not directly observed), CBD (kg m-3; stored × 100).
- **Versions on LFPS (2026-10-08):** LF2016 and LF2022–LF2025 (LF2020 is retired). For a 2021 fire, LF2022 already contains the fire's own scar, so **LF2016 is the only leak-free version**. Its 2017–2020 disturbance gap is partly covered by `nifc_fire_history`.
- **Time:**
  - `STATIC_VERSIONED`; the condition period is the version's calendar year, which is conservative (LF2024/LF2025 cover disturbances only through 30 Sep).
  - LF2016's release date is *reported*: full-CONUS fuel release 07/2020 (LF2016 Remap closeout report, Appendix 3), recorded as 2020-07-31.
  - The same report says LF2016 fuels were adjusted to be "2019 or 2020 capable" in areas disturbed 2009–2016 (flag `lf2016_fuels_2019_2020_capable`).
  - Other versions have no published release date and need `release_date` declared in config.
  - CBH units `Meters * 10` were confirmed in LANDFIRE's own `.aux.xml`.
  - Use `temporal_policy.versioned_static_rule: condition_date` for retrospective studies (pre-fire vintage released later; flagged), or `release_date` for operational realism.
- **Leakage:** never use a version whose condition period includes the fire. Its fuels already encode the burn scar.

### HRRR: `hrrr_aws`
- **Access:** NOAA Open Data bucket `noaa-hrrr-bdp-pds`, files `hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2` plus `.idx`. Only the needed GRIB messages are fetched, via HTTP Range requests.
- **Cycle horizons:** 00/06/12/18Z cycles run to f48, other cycles to f18 (verified by HEAD requests).
- **Cycle selection:** newest cycle with `cycle + assumed_latency (2 h) ≤ as_of` that reaches `as_of + max_lead`. The analysis (f00) is never used. S3 Last-Modified is recorded as evidence only.
- **Variables (bands per lead after as_of, `_fNN`):**
  - 10 m u/v wind, rotated from grid-relative to earth-relative (GRIB2 flag verified; NCEP Lambert-conformal rotation);
  - derived wind speed and direction;
  - 2 m temperature (K; GDAL unit normalisation disabled) and relative humidity (%);
  - gust (m s-1) and hourly precipitation (kg m-2).
- **Soil moisture (added 2026-10-08):** volumetric `SOILW_0CM`, `SOILW_10CM`, `SOILW_30CM` (m3 m-3) from the `wrfprs` product and `MSTAV` (moisture availability, %) from `wrfsfc`. These are RUC land-surface-model state, *not* observations. Over Caldor on 2021-08-29 the surface layer read 0.05 m3 m-3. This keyless route replaces SMAP, which needs an Earthdata login.
- **Limitations:** 3 km source; forecast skill varies with lead.

### gridMET: `gridmet`
- **Access:** THREDDS subset service `http://thredds.northwestknowledge.net:8080/thredds/ncss/MET/<var>/<var>_<year>.nc` with `accept=netcdf`. Verified live; `netcdf4` output returned an HDF error. CC0 licence.
- **Variables:** fm100, fm1000 (dead fuel moisture %), vs, th (wind), tmmx, tmmn, rmin, rmax, pr, erc, bi, vpd. Units and packing were verified from each file's attributes; scale and offset are applied as reported per file.
- **Day boundary:** a day is 07:00Z–07:00Z (midnight MST). Only days that ended, plus a 24 h latency, before as_of are used, so the as_of day itself is never used.
- **Wind direction:** resampled as u/v components. Interpolating angles directly would turn 350° and 10° into 180°.
- **Limitations:**
  - ~4 km resolution; winds come from 32 km NARR/NLDAS.
  - Archive values have been reprocessed (e.g. 2022-08 to 2024-03), so they can differ from what was available at the time (flagged).
  - CONUS only.

### GOES-R ABI Fire (FDC): `goes_fdc`
- **Access:** buckets `noaa-goes16/17/18`, prefix `ABI-L2-FDCC/YYYY/DDD/HH/`, S3 list API.
- **Times:** file names carry scan start, end and **creation** time. Creation time is used as a *reported* `available_at`; scans created after as_of are dropped.
- **Georeferencing:** GDAL reads the `Mask` and `Power` subdatasets with a geostationary CRS. The transform was checked against the file's own scan-angle coordinates and matches to under 0.2 m. GDAL's "Unhandled X/Y axis unit rad" warning is benign for this reason.
- **Output bands:** detections (count of fire-class scans), `frp_max_mw`, and `hours_since_detection` (right-censored at the lookback). Resampling is nearest, so 2–4 km pixel footprints stay blocks rather than becoming fake gradients.
- **Satellite choice:** choose explicitly. GOES-17 covers the West until early 2023, then GOES-18; GOES-16 covers the East.

### FIRMS VIIRS: `firms`
- **Access:** Area API `/api/area/csv/{MAP_KEY}/{SOURCE}/{w,s,e,n}/{1..5}/{DATE}`, or `local_csv` mode. 5000 transactions per 10 min.
- **Live status:** verified live 2026-10-08 for VIIRS_SNPP_SP and MODIS_SP.
- **MODIS (MODIS_NRT, MODIS_SP):**
  - confidence 0–100 % mapped to low/nominal/high at 30 % and 80 % (MODIS C6/C6.1 Active Fire User Guide v1.0, Giglio et al. 2021);
  - 1 km pixels (flag `modis_1km_footprints`);
  - the sensor is detected from the CSV header, and a VIIRS/MODIS mismatch is rejected so confidence semantics never mix.
- **Time rules:**
  - inputs: detections with `t + 3 h ≤ as_of`;
  - targets: detections with `as_of < t ≤ as_of + h`.
- **Limitations:**
  - footprints are drawn as axis-aligned rectangles;
  - no detection is not the same as no fire;
  - `_SP` archives are flagged as an NRT proxy;
  - MODIS is not supported.

### NIFC fire history: `nifc_fire_history`
- **Access:** ArcGIS FeatureServer `InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0/query`. GeoJSON output, server-side projection to the scene CRS (`outSR` honoured; verified), paginated, parsed strictly.
- **Bands:** `years_since_burn` (right-censored at `lookback_years`) and `burn_count`.
- **Leakage rule:** fire year Y is used only if 31 Dec of Y + 90 days ≤ as_of. The current fire and same-year fires are never included.
- **Live evidence:** the Caldor box contains 5 prior fires (1981–2019).
- **Limitations:** record completeness varies by agency and decade.

### Fire catalogue tool (not a provider): `fire-catalog`
- **Access:** `WFIGS_Interagency_Perimeters/FeatureServer/0/query`, attributes only, giving the point of origin, discovery and containment times, GACC, and final acres.
- **Output:** a `build-dataset` config.
- **Scene boxes:** fixed-size and centred on the **point of origin**, never on the final perimeter, which would leak where the fire ends up.
- **Cohort definition:** final acreage is used only to select which fires are included, and that is recorded under `_catalog`.
- **Why these layers can't give progression:** the public WFIGS layers hold one final perimeter per incident, e.g. Caldor's perimeter is dated 2026-08-24, a later certification. They cannot provide daily progression targets.

### Wildland Almanac (California): `wildland_almanac`
- **Access:** Source Cooperative STAC (`data.source.coop/wildland-almanac/california/v2026.1`), anonymous COG windows, CC BY 4.0. Documentation PDF pages are cited in the code.
- **Data:** annual 30 m `Fire_LCP`, an FBFM40 fuel model plus CC/CH/CBH/CBD, for every water year 1985–2025. Also vegetation fractions and hydrology.
- **Leakage rule:** `water_year: auto` picks the latest **complete** water year before as_of (Oct–Sep), so the year containing the fire is never used. Tested at the 30 Sep / 1 Oct boundary.
- **Why it matters:** this fixes LANDFIRE's 2017–2021 disturbance gap for California, because fuels reflect the previous year's fires. The release is 2026, so it needs `versioned_static_rule: condition_date`.
- **Canopy zeros:** Fire_LCP encodes "no forest canopy" as 0 (which is also nodata). Where the fuel model is valid, canopy 0 is emitted as a valid zero (flag `canopy_zero_where_fuel_valid`).

### NOAA SMOPS soil moisture: `smops_soil_moisture`
- **Access:** NOAA CoastWatch ERDDAP griddap `noaacwSMcdrDaily`, variable `sm` (m³ m⁻³), `.nc` subsets, keyless.
- **Data:** blended SMAP, SMOS, AMSR2, ASCAT and more; 0.25° daily; 2002-07 to 2022-12.
- **Time:** the day is 00Z–00Z, with a 24 h latency. It is a reprocessed CDR (Yin et al. 2022), flagged `cdr_reprocessed_values`.
- **Live evidence:** Caldor 2021-08-27 reads 0.21–0.23 m³ m⁻³.

### Live fuel moisture: `lfmc_globe`
- **Access:** Globe-LFMC 2.0 (Yebra et al. 2024, *Sci. Data*), figshare 25413790, CC0. Field samples are spatialised by inverse-distance weighting within `max_distance_km`. Only samples from on or before as_of minus 7 days are used, and none older than `max_age_days`. Site IDs and dates are recorded in provenance.
- **Why this source:**
  - the legacy NFMD endpoint is dead;
  - the FEMS successor gates sample values behind login;
  - Rao et al. (2020) gridded maps are Earth-Engine-only.
  
  Globe-LFMC is the CC0 superset of those field samples.
- **Live evidence:** Caldor 2021-08-29, 27 sites, scene median 101 % (nearest site 7 km away: manzanita at 108 % on 08-16).

### Local raster: `local_raster`
Any GeoTIFF with declared value kind, units and temporal info. A declared time that is not admissible at as_of makes the layer *missing*, not an error, so a time series uses it only from its availability onward.

## Not implemented

| Candidate | Status / reason |
|---|---|
| SMAP L4 directly | Needs an Earthdata login. SMAP is covered through SMOPS (which blends SMAP) and HRRR `SOILW`. |
| Gridded LFMC maps (Rao et al. 2020) | Google Earth Engine only (needs authentication). Field-sample LFMC is used via `lfmc_globe`. |
| Daily fire progression perimeters | Public WFIGS layers hold final perimeters only. FIRMS/GOES detections are the progression signal. |
