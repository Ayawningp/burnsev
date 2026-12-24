# burnsev

A tested Python package that maps wildfire burn severity from Sentinel-2 imagery, streamed from the cloud with no full-scene downloads.

It compares a pre-fire and a post-fire scene using the differenced Normalized Burn Ratio (dNBR), classifies the result into standard severity classes, and reports burned area per class inside the fire perimeter.

## How it works

1. **Search** Earth Search (a free STAC API) for clear Sentinel-2 L2A scenes before and after the fire.
2. **Load** only the needed bands (B8A, B12, SCL) lazily as Cloud-Optimized GeoTIFFs with xarray and Dask.
3. **Clean** the data: convert to reflectance, mask clouds and shadows with the scene classification layer, and align the bands onto one UTM grid.
4. **Measure** NBR, dNBR, severity classes, and area per class clipped to the perimeter.
5. **Output** COGs with provenance metadata, a CSV of class areas and a JSON provenance record, via the `burnsev` CLI.
6. **Compare** several fires: a batch run exports tidy Parquet tables (a star schema) for Power BI, pandas or DuckDB.

Main study area: the January 2025 Palisades fire, Los Angeles (UTM zone 11N, EPSG:32611). The Eaton (2025) and Airport (2024) fires run from the same code, each from its own config file.

## Status

Phases 0–9 are implemented and the tests pass offline. Phase 10 (zonal statistics by census tract) is next.

| Phase | Issue | Status |
| --- | --- | --- |
| 0 · Coordinate reference systems | [#1](https://github.com/Ayawningp/burnsev/issues/1) | Done |
| 1 · Scene search with STAC | [#2](https://github.com/Ayawningp/burnsev/issues/2) | Done |
| 2 · Lazy loading from the cloud | [#3](https://github.com/Ayawningp/burnsev/issues/3) | Done |
| 3 · Cleaning the pixels | [#4](https://github.com/Ayawningp/burnsev/issues/4) | Done |
| 4 · Measuring burn severity | [#5](https://github.com/Ayawningp/burnsev/issues/5) | Done |
| 5 · Output and packaging | [#6](https://github.com/Ayawningp/burnsev/issues/6) | Done |
| 6 · Demo notebook | [#7](https://github.com/Ayawningp/burnsev/issues/7) | Done |
| 7 · Validation against building damage data | [#10](https://github.com/Ayawningp/burnsev/issues/10) | Done |
| 8 · Index, threshold and scene sensitivity | [#11](https://github.com/Ayawningp/burnsev/issues/11) | Done |
| 9 · Multi-fire batch and table export | [#12](https://github.com/Ayawningp/burnsev/issues/12) | Done for three fires; Park 2024 not run yet |
| 10 · Zonal statistics on vector zones | [#13](https://github.com/Ayawningp/burnsev/issues/13) | Next |
| 11 · Post-fire recovery time series | [#14](https://github.com/Ayawningp/burnsev/issues/14) | Planned |
| 12 · Power BI report | [#15](https://github.com/Ayawningp/burnsev/issues/15) | Planned |

The full learning roadmap, with concepts, tasks, test gates and traps for each phase, is in [docs/roadmap.md](docs/roadmap.md) (phases 0–6) and [docs/burnsev-extension-issues.md](docs/burnsev-extension-issues.md) (phases 7–12). For a guided tour of one run, open [notebooks/demo.ipynb](notebooks/demo.ipynb).

## Getting started

Requires Python 3.14+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Tests run offline on small synthetic fixtures; no network access or downloads needed.

## Usage

### One fire

Run the built-in Palisades configuration from the repo root (needs network access; the perimeter goes in `data/`, see [scripts/dNBR_in_vs_out.py](scripts/dNBR_in_vs_out.py) for how to fetch it):

```bash
burnsev --fire palisades -v
```

Or describe another fire in a TOML file (relative paths are relative to the file):

```toml
name = "myfire"
perimeter = "myfire_perimeter.geojson"
fire_start = 2025-01-07
fire_end = 2025-01-31
pre_window = [2024-12-01, 2025-01-06]
post_window = [2025-02-01, 2025-02-28]
crs = "EPSG:32611"                  # the fire's UTM zone; northern California is mostly 32610
display_name = "My Fire"            # optional label for reports; `name` is the stable id
biome = "chaparral"                 # optional
```

```bash
burnsev --config myfire.toml
```

`--perimeter`, `--items` (a saved STAC search instead of a live one) and `--out` override the config. `python -m burnsev` works the same way. Bad input (unknown fire, missing file, perimeter without a valid CRS, no usable scenes) exits with code 2 and a one-line message.

### Several fires

```bash
python scripts/fetch_perimeters.py     # Eaton, Airport and Park perimeters into data/
burnsev batch configs/palisades.toml configs/fires/*.toml --out outputs/tables -v
```

This includes the Park fire, which is about 18 times the size of Palisades. List the config files one by one to leave it out.

A fire that fails is logged and skipped, and the rest still run. The tables hold only the fires that worked in the latest batch, so pass every config you want in them.

| Exit code | Meaning |
| --- | --- |
| 0 | Every fire worked |
| 2 | Bad input, such as no matching config or two configs with the same `name` |
| 3 | At least one fire failed; the tables hold the others |

### Outputs

Each fire writes to `outputs/<fire>/`:

| File | Contents |
| --- | --- |
| `dnbr.tif` | dNBR, float32 COG, NaN where unmeasurable |
| `severity.tif` | Severity classes 0–4, uint8 COG, nodata 255 |
| `class_areas.csv` | Hectares and fraction of the perimeter per class, plus the unmeasured area |
| `provenance.json` | Source scene ids and dates, parameters, package version, perimeter file hash, run time |

`burnsev batch` also writes to `outputs/tables/`:

| File | One row per | Contents |
| --- | --- | --- |
| `fact_class_area.parquet` | fire, zone and class | Hectares, with unmeasured area in its own row and column |
| `dim_fire.parquet` | fire | Name, start date, post-fire scene, area, biome |
| `dim_severity_class.parquet` | index and class | Class names, thresholds, sort order |
| `dim_zone.parquet` | zone | Only the whole fire so far; phase 10 adds census tracts |
| `tables_provenance.json` | | Which runs fed each table, and any failures |

Column names, types and keys are defined in one place, [src/burnsev/schema.py](src/burnsev/schema.py), and checked before anything is written. The tables store hectares, not percentages, because averaging percentages across fires of different sizes gives wrong answers.

Files are written atomically. Two runs on the same inputs give identical outputs; only `created` in `provenance.json` changes.

## Results

EFFIS thresholds, 20 m pixels, hectares inside the perimeter:

| Class | Palisades 2025 | Eaton 2025 | Airport 2024 |
| --- | ---: | ---: | ---: |
| Unburned or regrowth | 585.3 (6.1%) | 412.8 (7.3%) | 118.5 (1.2%) |
| Low | 1,066.4 (11.1%) | 1,144.4 (20.2%) | 273.2 (2.9%) |
| Moderate-low | 1,513.4 (15.8%) | 1,369.8 (24.2%) | 871.8 (9.2%) |
| Moderate-high | 2,997.0 (31.2%) | 1,160.4 (20.5%) | 2,954.4 (31.1%) |
| High | 2,821.4 (29.4%) | 893.8 (15.8%) | 4,808.7 (50.6%) |
| Not measured (cloud, shadow, no data) | 624.8 (6.5%) | 688.3 (12.1%) | 486.0 (5.1%) |
| **Total (rasterized perimeter)** | **9,608.3** | **5,669.6** | **9,512.6** |
| Official area | 9,489 | 5,674 | 9,521 |
| Scenes (before, after) | 2024-12-18, 2025-02-21 | 2024-12-18, 2025-02-21 | 2024-08-25, 2024-11-08 |

**Known issue: the Palisades total is about 122 ha (1.3%) too high.** Two areas that appear to be unburned islands are stored in the source perimeter file as extra polygons instead of holes, so they are counted as part of the fire. Most of that area is in the two lowest classes; moderate-high and high change by about 1 ha.

### How far to trust it

- **It is not a building damage map.** Against 10,403 inspected structures in the Palisades fire (CAL FIRE DINS), overall agreement is 23.5%. Of 6,688 destroyed structures, only 13 sit on "high" pixels and 1,140 on "unburned" ones. dNBR measures lost vegetation, and a house on a paved lot has little to lose.
- **Thresholds matter about as much as the index.** For Palisades, moving the EFFIS thresholds by ±20% takes the "high" class from 1,193 to 4,713 ha. Switching between four indices, each with thresholds from Parks et al. (2014), gives 5,895 to 7,004 ha. Using the February 1 scene instead of February 21 changes "high" by only about 130 ha.
- **The thresholds are generic,** not calibrated on field plots from these fires. The demo notebook compares Palisades with the official soil burn severity map: the spatial pattern is similar, but `burnsev` puts far more land in "high".
- **Seasons differ between fires.** Airport compares August with November, so some of its dNBR is seasonal drying or lower sun. Be careful when ranking the fires against each other.

## Layout

```
src/burnsev/   library code and the CLI
configs/       palisades.toml, more fires in fires/, and the damage crosswalks
tests/         pytest suite and offline fixtures
scripts/       live runs and diagnostics (need network access or local data)
notebooks/     demo of one run
docs/          learning roadmap
```

## Data

Sentinel-2 Level-2A surface reflectance, collection `sentinel-2-c1-l2a`, from [Element 84 Earth Search](https://github.com/Element84/earth-search). The imagery is hosted as COGs in a [public AWS bucket](https://registry.opendata.aws/sentinel-2-l2a-cogs/); no account is required.

Fire perimeters come from [NIFC WFIGS](https://data-nifc.opendata.arcgis.com/datasets/nifc::wfigs-interagency-fire-perimeters/about), and structure damage from CAL FIRE DINS. Neither is committed; both go in `data/`.
