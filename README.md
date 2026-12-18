# burnsev

A tested Python package that maps wildfire burn severity from Sentinel-2 imagery, streamed from the cloud with no full-scene downloads.

It compares a pre-fire and a post-fire scene using the differenced Normalized Burn Ratio (dNBR), classifies the result into standard severity classes, and reports burned area per class inside the fire perimeter.

## How it works

1. **Search** Earth Search (a free STAC API) for clear Sentinel-2 L2A scenes before and after the fire.
2. **Load** only the needed bands (B8A, B12, SCL) lazily as Cloud-Optimized GeoTIFFs with xarray and Dask.
3. **Clean** the data: convert to reflectance, mask clouds and shadows with the scene classification layer, and align the bands onto one UTM grid.
4. **Measure** NBR, dNBR, severity classes, and area per class clipped to the perimeter.
5. **Output** COGs with provenance metadata, a CSV of class areas and a JSON provenance record, via the `burnsev` CLI.

Study area: the January 2025 Palisades fire, Los Angeles (UTM zone 11N, EPSG:32611).

## Status

Phases 0–5 are done: the full pipeline runs end to end from one command, and the tests pass offline. Phase 6 (demo notebook) is next.

| Phase | Issue | Status |
| --- | --- | --- |
| 0 · Coordinate reference systems | [#1](https://github.com/Ayawningp/burnsev/issues/1) | Done |
| 1 · Scene search with STAC | [#2](https://github.com/Ayawningp/burnsev/issues/2) | Done |
| 2 · Lazy loading from the cloud | [#3](https://github.com/Ayawningp/burnsev/issues/3) | Done |
| 3 · Cleaning the pixels | [#4](https://github.com/Ayawningp/burnsev/issues/4) | Done |
| 4 · Measuring burn severity | [#5](https://github.com/Ayawningp/burnsev/issues/5) | Done |
| 5 · Output and packaging | [#6](https://github.com/Ayawningp/burnsev/issues/6) | Done |
| 6 · Demo notebook | [#7](https://github.com/Ayawningp/burnsev/issues/7) | Next |
| Extensions | [#8](https://github.com/Ayawningp/burnsev/issues/8) (engineering), [#9](https://github.com/Ayawningp/burnsev/issues/9) (analysis) | |

The full learning roadmap, with concepts, tasks, test gates and traps for each phase, is in [docs/roadmap.md](docs/roadmap.md).

## Getting started

Requires Python 3.11+ (config files are read with `tomllib`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Tests run offline on small synthetic fixtures; no network access or downloads needed.

## Usage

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
```

```bash
burnsev --config myfire.toml
```

`--perimeter`, `--items` (a saved STAC search instead of a live one) and `--out` override the config. `python -m burnsev` works the same way. Bad input (unknown fire, missing file, perimeter without a valid CRS, no usable scenes) exits with code 2 and a one-line message.

### Outputs

Written to `outputs/<fire>/`:

| File | Contents |
| --- | --- |
| `dnbr.tif` | dNBR, float32 COG, NaN where unmeasurable |
| `severity.tif` | Severity classes 0–4, uint8 COG, nodata 255 |
| `class_areas.csv` | Hectares and fraction of the perimeter per class, plus the unmeasured area |
| `provenance.json` | Source scene ids and dates, parameters, package version, perimeter file hash, run time |

Files are written atomically. Two runs on the same inputs give identical outputs; only `created` in `provenance.json` changes.

## Results: Palisades fire

First live run, with EFFIS thresholds, 20 m pixels and a February 2025 post-fire scene:

| Class | Hectares | Share of perimeter |
| --- | ---: | ---: |
| Unburned or regrowth | 585.3 | 6.1% |
| Low | 1,066.4 | 11.1% |
| Moderate-low | 1,513.4 | 15.8% |
| Moderate-high | 2,997.0 | 31.2% |
| High | 2,821.4 | 29.4% |
| Not measured (cloud, shadow, no data) | 624.8 | 6.5% |
| **Total (rasterized perimeter)** | **9,608.3** | |

The rasterized perimeter is within about 1% of the official ~23,400 acres (~9,470 ha).

Caveats: these are generic thresholds, not calibrated against field plots for this fire. dNBR was designed for vegetation, so the "high" class means something different in the burned neighbourhoods than in the chaparral. The results have not yet been compared with an official severity product (MTBS or BAER); that comparison is part of Phase 6.

## Layout

```
src/burnsev/   library code (one module per phase) and the CLI
tests/         pytest suite and offline fixtures
scripts/       live diagnostic scripts (need network access)
docs/          learning roadmap
```

## Data

Sentinel-2 Level-2A surface reflectance, collection `sentinel-2-c1-l2a`, from [Element 84 Earth Search](https://github.com/Element84/earth-search). The imagery is hosted as COGs in a [public AWS bucket](https://registry.opendata.aws/sentinel-2-l2a-cogs/); no account is required.