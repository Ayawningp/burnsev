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

Phases 0–12 are implemented. The test suite runs offline.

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
| 9 · Multi-fire batch and table export | [#12](https://github.com/Ayawningp/burnsev/issues/12) | Done |
| 10 · Zonal statistics on vector zones | [#13](https://github.com/Ayawningp/burnsev/issues/13) | Done |
| 11 · Post-fire recovery time series | [#14](https://github.com/Ayawningp/burnsev/issues/14) | Done |
| 12 · Power BI report | [#15](https://github.com/Ayawningp/burnsev/issues/15) | Done |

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
| `dim_zone.parquet` | zone | The whole fire, plus census tracts if the batch was run with `--zones` |
| `tables_provenance.json` | | Which runs fed each table, and any failures |

Column names, types and keys are defined in one place, [src/burnsev/schema.py](src/burnsev/schema.py), and checked before anything is written. The tables store hectares, not percentages, because averaging percentages across fires of different sizes gives wrong answers.

Files are written atomically. Two runs on the same inputs give identical outputs; only `created` in `provenance.json` changes.

## Results

EFFIS thresholds, 20 m pixels, hectares inside the perimeter:

| Class | Palisades 2025 | Eaton 2025 | Airport 2024 |
| --- | ---: | ---: | ---: |
| Unburned or regrowth | 496.7 (5.2%) | 412.8 (7.3%) | 118.5 (1.2%) |
| Low | 1,038.0 (10.9%) | 1,144.4 (20.2%) | 273.2 (2.9%) |
| Moderate-low | 1,509.5 (15.9%) | 1,369.8 (24.2%) | 871.8 (9.2%) |
| Moderate-high | 2,996.2 (31.6%) | 1,160.4 (20.5%) | 2,954.4 (31.1%) |
| High | 2,821.2 (29.7%) | 893.8 (15.8%) | 4,808.7 (50.6%) |
| Not measured (cloud, shadow, no data) | 624.8 (6.6%) | 688.3 (12.1%) | 486.0 (5.1%) |
| **Total (rasterized perimeter)** | **9,486.4** | **5,669.6** | **9,512.6** |
| Official area | 9,489 | 5,674 | 9,521 |
| Scenes (before, after) | 2024-12-18, 2025-02-21 | 2024-12-18, 2025-02-21 | 2024-08-25, 2024-11-08 |

### How far to trust it

- **It is not a building damage map.** Against 10,403 inspected structures in the Palisades fire (CAL FIRE DINS), overall agreement is 23.5%. Of 6,688 destroyed structures, only 13 sit on "high" pixels and 1,140 on "unburned" ones. dNBR measures lost vegetation, and a house on a paved lot has little to lose.
- **Thresholds matter more than the index.** For Palisades, the same dNBR gives 2,821 ha of "high" with the EFFIS thresholds and 6,015 ha with those from Parks et al. (2014). Moving the EFFIS thresholds by ±20% takes it from 1,193 to 4,712 ha. Switching between four indices, each with its Parks thresholds, gives 5,894 to 7,002 ha. Using the February 1 scene instead of February 21 changes "high" by only about 130 ha.
- **The thresholds are generic,** not calibrated on field plots from these fires. The demo notebook compares Palisades with the official soil burn severity map: the spatial pattern is similar, but `burnsev` puts far more land in "high".
- **Seasons differ between fires.** Airport compares August with November, so some of its dNBR is seasonal drying or lower sun. Be careful when ranking the fires against each other.

## Power BI report

[powerbi/burnsev.pbip](powerbi/burnsev.pbip) turns the exported tables into a six-page report: how much burned, how badly, where, how fast it is recovering, and how far to trust the answer. It is saved as a Power BI Project, so changes show up as text in git. Python does all the raster work; the report only reads the tables.

Percentages here are shares of **measured** land, so they are higher than in the table above, which divides by the whole perimeter (Palisades "high": 31.8% here, 29.7% there).

### Overview

Airport burned the most severely, with 53% of its measured land in the "high" class. The combined total mostly describes Park, which is 87% of the measured area.

![Overview page: burned hectares, high severity share and unmeasured share for four fires](docs/images/overview.png)

### Severity and method

The same Palisades imagery gives anywhere from 13% to 84% "high", depending on the index and thresholds.

![Severity page: class mix by fire, and Palisades high severity by index and threshold shift](docs/images/severity.png)

### Tract map

Census tracts cut to each fire's perimeter, colored by high severity share on one 0–60% scale. Tracts with under 10 measured hectares are left uncolored. A pale tract does not mean little property damage.

![Tract map page: high severity share by census tract for four fires](docs/images/tract-map.png)

Right-click a tract and choose **Drill through** for its details.

![Tract detail page for Census Tract 8005.06](docs/images/tract-detail.png)

### Recovery

The share of lost NBR regained, adjusted for the change in nearby unburned land. From August 2025 to August 2026, high severity land at Eaton went from 33% to 52%, while Palisades stayed at about 45%. The winter peak is most likely seasonal grass, not lasting recovery.

![Recovery page: monthly recovery curves and August values for Eaton and Palisades](docs/images/recovery.png)

### Caveats

![Caveats page: agreement with building inspections and five limits of the data](docs/images/caveats.png)

### Opening it

You need Power BI Desktop (Windows only) and the tables in `outputs/tables/`, which are not committed. To rebuild them, run these from the repo root, after the steps under [Several fires](#several-fires). Two inputs have to be downloaded into `data/` by hand: the CAL FIRE DINS points (`dins_download.gpkg`) and the SILVIS 1990–2020 wildland-urban interface blocks for California.

```bash
python scripts/fetch_tracts.py
burnsev batch configs/palisades.toml configs/fires/*.toml --zones data/cb_2024_06_tract_500k.zip --out outputs/tables
python scripts/clip_wui.py
python scripts/validate_palisades.py --urban data/palisades_wui2020_interface.gpkg
python scripts/sweep_palisades.py
python scripts/recovery_series.py configs/palisades.toml configs/fires/eaton_2025.toml --zones data/cb_2024_06_tract_500k.zip
```

Then open the report, go to **Transform data > Edit parameters**, set `TablesFolder` to your own `outputs\tables\` folder (keep the last backslash), and refresh.

## Layout

```
src/burnsev/   library code and the CLI
configs/       palisades.toml, more fires in fires/, and the damage crosswalks
tests/         pytest suite and offline fixtures
scripts/       live runs and diagnostics (need network access or local data)
notebooks/     demo of one run
powerbi/       Power BI report (.pbip) and its map shapes
docs/          learning roadmap and report screenshots
```

## Data

Sentinel-2 Level-2A surface reflectance, collection `sentinel-2-c1-l2a`, from [Element 84 Earth Search](https://github.com/Element84/earth-search). The imagery is hosted as COGs in a [public AWS bucket](https://registry.opendata.aws/sentinel-2-l2a-cogs/); no account is required.

Fire perimeters come from [NIFC WFIGS](https://data-nifc.opendata.arcgis.com/datasets/nifc::wfigs-interagency-fire-perimeters/about), and structure damage from CAL FIRE DINS. Neither is committed; both go in `data/`.
