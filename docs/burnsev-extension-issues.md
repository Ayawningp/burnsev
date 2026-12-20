# burnsev: analysis + Power BI extension issues

Six issues, one per phase, in the same layout as `docs/roadmap.md`. Each block below is one issue: the `Title:` line is the issue title, everything under it is the body.

Suggested labels: `phase`, `analysis` (7, 8, 11), `engineering` (9, 10), `bi` (12).

These supersede the single "One analysis extension" issue (#9). Either close #9 with a link to these, or keep it as the parent and add these as sub-issues.

---

Title: **Phase 7: Validate severity against reference data**

## Goal

Find out whether the Palisades severity map is *right*, not just internally consistent. This is the remote sensing core of the analysis branch. You write the sampling and agreement logic; Claude writes the failing tests and fixtures.

## Fundamentals

- **Independent reference.** You need a source that wasn't derived from your own pipeline. Candidates, in order of availability:
  - CAL FIRE DINS structure-damage points (Palisades is published). Points with a damage category per structure.
  - USGS MTBS severity rasters. They usually lag a year or more, so check whether 2025 fires are mapped yet.
  - BAER soil burn severity (SBS), if released for Palisades.
- **Point-in-raster sampling.** For each reference point, read the class of the pixel it falls in. Both must be in the same CRS first, and the point is reprojected to the raster's CRS, never the other way around.
- **Confusion matrix.** Rows are reference classes, columns are your classes. Overall accuracy hides class imbalance, so also report per-class producer's and user's accuracy:

```latex
\text{PA}_k = \frac{n_{kk}}{\sum_j n_{kj}} \qquad \text{UA}_k = \frac{n_{kk}}{\sum_i n_{ik}}
```

- **DINS is not dNBR.** DINS measures structure damage; dNBR measures vegetation change. You're testing *association*, not a one-to-one mapping. Write down your crosswalk (e.g. DINS "Destroyed" ↔ moderate-high/high) before you look at the results.

## Tasks

- [ ] Save a small reference fixture: a few dozen DINS points (or a clipped MTBS tile) as GeoJSON/GeoTIFF in `tests/fixtures/`.
- [ ] Write `load_reference(path) -> GeoDataFrame` that asserts CRS on load.
- [ ] Write `sample_classes(points, classes) -> Series`, which reprojects points to the raster CRS and samples the class at each point. Points on NoData pixels (255) are reported separately, not dropped silently.
- [ ] Write `confusion(reference, predicted, labels) -> DataFrame` plus `accuracy_report()` (overall, PA, UA, count of unmeasurable points).
- [ ] Write the reference → severity crosswalk as config, not code.
- [ ] Split results by land cover (WUI/urban vs wildland), using a simple urban mask or the SCL class at the point.
- [ ] Export the confusion table as Parquet (it becomes a Power BI input in phase 12).

## Test gates

- A synthetic 4 × 4 class raster plus hand-placed points returns the hand-computed confusion matrix.
- Points in EPSG:4326 and a raster in EPSG:32611 sample the same pixels as pre-reprojected points.
- `sample_classes` raises on a missing or mismatched CRS, rather than guessing.
- Points outside the raster bounds or on NoData are counted in `unmeasurable`, not in any class.
- Row and column sums of the matrix equal the number of measurable points.

## Traps

- Using `set_crs` instead of `to_crs` on the reference points (phase 0 trap, now on vector data).
- Comparing an initial assessment (Feb 2025 post scene) against a reference made a year later.
- DINS points cluster in neighbourhoods, which is exactly where dNBR is weakest. A low agreement score may be telling you something real about the method, not a bug.

## Live checks (your machine)

- Download the real DINS/MTBS data for Palisades and run the full report.

---

Title: **Phase 8: Index and threshold sensitivity (dNBR vs RdNBR vs RBR)**

## Goal

Find out how much the answer depends on choices you made: which index, which thresholds, which scene date. A result that moves a lot under reasonable choices needs wide error bars in the write-up. You write the indices and the sweep.

## Fundamentals

- **Why relative indices.** dNBR measures absolute change, so sparse pre-fire vegetation (chaparral, grassland) can't produce a large dNBR even when it burns completely. Relative indices divide by how much vegetation was there to begin with:

```latex
\text{RdNBR} = \frac{\text{dNBR}}{\sqrt{\lvert \text{NBR}_{\text{pre}} \rvert}} \qquad \text{RBR} = \frac{\text{dNBR}}{\text{NBR}_{\text{pre}} + 1.001}
```

  RdNBR (Miller & Thode 2007) blows up as NBR_pre → 0. RBR (Parks et al. 2014) adds 1.001 to avoid that. Check each paper's scaling convention (×1000 or not) before comparing thresholds.

- **Offset correction.** Unburned land still changes between dates (phenology, sun angle). Subtract the mean dNBR of an unburned buffer outside the perimeter:

```latex
\text{dNBR}_{\text{offset}} = \text{dNBR} - \overline{\text{dNBR}}_{\text{unburned}}
```

  Your inside-vs-outside histogram script already computes the outside distribution.

## Tasks

- [ ] Add `rdnbr(pre, d)`, `rbr(pre, d)` and `offset_dnbr(d, unburned_mask)` to `severity.py` (or a new `indices.py`).
- [ ] Write `unburned_buffer(perimeter, inner_m, outer_m)`, a ring outside the perimeter, built in UTM metres.
- [ ] Write `sensitivity_sweep(config) -> DataFrame` over: index ∈ {dNBR, offset dNBR, RdNBR, RBR}, threshold shift ∈ {−0.05, 0, +0.05}, post scene ∈ {chosen, next-best clear}.
- [ ] Output a tidy table with one row per (index, shift, scene, class) and columns for hectares and fraction.
- [ ] If phase 7 is done, rerun the agreement report for each index and add an accuracy column.
- [ ] Export `fact_sensitivity.parquet`.

## Test gates

- RdNBR and RBR match hand-computed values on a 3 × 3 synthetic raster.
- NBR_pre = 0 gives NaN for RdNBR (not inf) and a finite value for RBR.
- With a constant +0.05 change everywhere, offset dNBR is ≈ 0 everywhere.
- The buffer doesn't overlap the perimeter, and its area matches the vector calculation in UTM.
- Each sweep configuration's class hectares plus masked hectares equals the perimeter area (same tolerance as phase 4).

## Traps

- Applying dNBR thresholds to RdNBR. They're different scales and need their own thresholds from the literature.
- Building the buffer in EPSG:4326, which makes the "metre" distances wrong.
- A buffer that includes other burned areas or urban land, which biases the offset.

## Live checks (your machine)

- Fetch the next-best post scene from STAC and run the full sweep.

---

Title: **Phase 9: Multi-fire batch and the tabular export contract**

## Goal

Run the pipeline for several fires from config files, and define the tables everything downstream (zonal stats, recovery, Power BI) will write to. This is the engineering hinge of the extension. Claude scaffolds the schema tests; you write the batch runner and the exporters.

## Fundamentals

- **Star schema.** Analytics tools want facts (numbers to aggregate) separated from dimensions (things to filter or group by), joined on keys:
  - `dim_fire` (fire_id, name, start_date, post_scene_id, area_ha, biome)
  - `dim_severity_class` (class_id, name, index, lower, upper, sort_order)
  - `dim_zone` (zone_id, zone_type, name). Filled in by phase 10.
  - `fact_class_area` (fire_id, zone_id, class_id, index, hectares, masked_hectares)
- **Export raw quantities, not ratios.** Store hectares. Percentages are computed later as measures, because averaging percentages across rows gives wrong answers.
- **Parquet.** A columnar file format with a typed schema. Power BI, pandas and DuckDB all read it natively. A schema contract test catches column drift before a dashboard silently breaks.

## Tasks

- [ ] Add `configs/eaton.toml` plus 2–3 mostly wildland California fires (e.g. a 2024 fire with an MTBS product, for phase 7).
- [ ] Write `run_batch(config_paths) -> list[Result]`. One fire failing logs the error and continues, and the run exits non-zero at the end if any failed.
- [ ] Write `export.py` with `to_fact_class_area(results)`, `to_dim_fire(results)` and `write_tables(tables, out_dir)`.
- [ ] Define the schema in one place (`schema.py`: column names, dtypes, key columns).
- [ ] Add a `burnsev batch configs/*.toml --out outputs/tables` CLI command.
- [ ] Record each table's source run ids in the provenance JSON.

## Test gates

- Schema contract: every written table has exactly the declared columns and dtypes.
- Keys are unique in every dim table, and every fact foreign key exists in its dim.
- `sum(hectares) + sum(masked_hectares)` per fire equals that fire's phase 4 `class_areas` total (no area lost or double-counted in export).
- A batch with one deliberately broken config writes outputs for the others and exits non-zero.
- Re-running the batch produces identical Parquet content (idempotence, as in phase 5).

## Traps

- Using fire names as keys. Use stable ids, since names get renamed and duplicated.
- Mixing pixel resolutions across fires (20 m vs 10 m runs) in one fact table without a resolution column.
- Writing floats with NaN where a 0 is meant (zero hectares of a class is 0, not missing).

## Live checks (your machine)

- Full live batch over all configured fires, with timing logged per fire.

---

Title: **Phase 10: Zonal statistics on vector zones**

## Goal

Answer "where did it burn, by neighbourhood?" by overlaying the severity raster on census tracts (or ZIP codes), and produce map-ready polygons for Power BI. This is your main vector and CRS workout. You write the overlay and aggregation.

## Fundamentals

- **Intuition.** A zone is a cookie cutter. Zonal stats is "for each cutter, count the pixels of each class inside it." The hard part is the edges: a tract half inside the perimeter, and pixels split by a tract boundary.
- **Three ways to assign pixels to zones,** from crudest to best:
  1. Pixel-centre in polygon (`rasterize` the zones onto the grid). Fast, but edge pixels go all-or-nothing.
  2. `all_touched=True`. Overcounts edges, and neighbouring zones double-count.
  3. Coverage-weighted (`exactextract`). Each pixel contributes the fraction of its area inside the zone. This is the industry-standard answer.
- **Two CRSs, two jobs.** Compute in the raster's UTM CRS (or EPSG:5070 for multi-zone areas). Export display geometry in EPSG:4326, because that's what Power BI map visuals expect.
- **Simplification.** Tract polygons have thousands of vertices. Simplify in a projected CRS with a tolerance in metres, preserving topology, before exporting.

## Tasks

- [ ] Save a fixture of 3–4 hand-drawn zone polygons over the synthetic raster.
- [ ] Write `load_zones(path, id_col) -> GeoDataFrame` with CRS assertion and a unique-id check.
- [ ] Write `zonal_class_areas(classes, zones, method="exact") -> DataFrame` returning (zone_id, class_id, hectares, masked_hectares).
- [ ] Implement `method="centre"` too, and compare the two on Palisades. Write down the size of the difference.
- [ ] Clip zones to the perimeter, keeping each zone's total area and burned area so you can compute the "% of tract burned" measure later.
- [ ] Write `export_display_geometry(zones, tolerance_m) -> GeoJSON/TopoJSON` in EPSG:4326.
- [ ] Fill `dim_zone`, and extend `fact_class_area` with real zone ids.

## Test gates

- A zone exactly covering a 2 × 2 block of pixels gets exactly 4 × 400 m² with both methods.
- A zone covering half a pixel gets 200 m² with `exact`.
- The sum over all zones equals the raster total for the area the zones cover (no double counting at shared edges).
- Overlay raises if zones and raster CRSs differ (assert before overlay, as per your gates).
- Exported geometry is valid, in EPSG:4326, and keeps one feature per zone_id.

## Traps

- Simplifying in degrees. The tolerance means a different ground distance at every latitude.
- Using `all_touched=True` for areas. Fine for masks, wrong for totals.
- Tracts that extend into the ocean (Palisades is coastal). Use TIGER's water-clipped "cartographic boundary" files, or clip land yourself.

## Live checks (your machine)

- Download TIGER/Line (or cartographic boundary) tracts for LA County and run for Palisades and Eaton.

---

Title: **Phase 11: Post-fire recovery time series**

## Goal

Track how burned land recovers month by month, per severity class and per zone. This is the most "remote sensing analyst" phase: a time stack, per-date cloud masking, and an interpretation question at the end. You write the stack loading and the aggregation.

## Fundamentals

- **Intuition.** One post-fire scene is a snapshot. A monthly NBR series shows the scar fading as vegetation regrows. Chaparral resprouts fast; high-severity patches often lag.
- **The time dimension changes the cost.** Twenty-plus dates × bands × AOI. This is where the Dask chunk tuning you deferred from phase 2 pays off: chunk along `time` = 1 and keep spatial chunks moderate.
- **Per-date masking.** Every date gets its own SCL mask. Monthly composites take the median of clear pixels within the month, and months with too few clear pixels are flagged, not filled.
- **Recovery metric.** One common choice is the fraction of NBR lost that has come back:

```latex
R(t) = \frac{\text{NBR}(t) - \text{NBR}_{\text{post}}}{\text{NBR}_{\text{pre}} - \text{NBR}_{\text{post}}}
```

  R = 0 means no recovery, R = 1 means back to pre-fire. Undefined where the denominator ≈ 0 (unburned pixels), so compute it only inside burned classes.

## Tasks

- [ ] Extend `stac.py` with `search_series(aoi, start, end, max_cloud)`, and save a small multi-date fixture.
- [ ] Write `load_series(items, grid) -> Dataset` (lazy, explicit resampling, same grid as the fire's phase 4 run).
- [ ] Write `monthly_composite(ds, min_valid_frac)` returning median NBR per month plus a `valid_fraction` variable.
- [ ] Write `recovery_by_class(series, classes, zones=None) -> DataFrame` with (fire_id, zone_id, class_id, month, median_nbr, recovery, valid_fraction).
- [ ] Export `fact_recovery.parquet`.
- [ ] Interpretation note (in the issue or the notebook): which class recovers fastest, and does it match chaparral resprouting expectations?

## Test gates

- The loaded series stays Dask-backed until export.
- On a synthetic stack with a known linear recovery, the computed R(t) matches it within float tolerance.
- A month where every pixel is cloudy gives NaN with `valid_fraction = 0`, not a fill value or a carried-forward value.
- Every month in the series lands on the same grid as the phase 4 classes (transform equality, not just shape).
- Peak memory on the fixture stays under a set budget (measure with a small Dask-local test).

## Traps

- Mixing processing baselines across the series (the BOA_ADD_OFFSET change from phase 3). Check each item's scale and offset rather than assuming.
- Seasonal greening read as recovery. Compare against the same months in the unburned buffer from phase 8.
- Computing everything at once. Write per-month results incrementally so a crash doesn't lose an hour of reads.

## Live checks (your machine)

- Full Feb 2025 → present series for Palisades and Eaton, with timing and peak memory logged.

---

Title: **Phase 12: Power BI report**

## Goal

A Power BI report that answers the stakeholder questions (how much burned, how badly, where, how fast is it recovering, how sure are we) using only the exported tables. The pipeline stays the source of truth: Power BI reads, it never transforms raster-derived numbers. You build the model, measures and pages yourself.

## Fundamentals

- **Power BI is a tabular tool.** It doesn't render rasters. Maps come from the EPSG:4326 zone polygons (phase 10). The pixel-level map stays in the notebook.
- **Model.** Load the Parquet folder with Power Query and relate each fact table to its dims (one-to-many, single direction). Mark a date table for the recovery months.
- **Measures, not columns,** for anything that's a ratio:

```
Burned ha        = SUM ( fact_class_area[hectares] )
High severity %  = DIVIDE ( CALCULATE ( [Burned ha], dim_severity_class[name] = "High" ), [Burned ha] )
Unmeasured %     = DIVIDE ( SUM ( fact_class_area[masked_hectares] ), [Burned ha] + SUM ( fact_class_area[masked_hectares] ) )
```

- **Version control.** Save as a Power BI Project (`.pbip`) rather than `.pbix`. It's a folder of text files (report and semantic model definitions) that git can diff. Commit it under `powerbi/`.

## Tasks

- [ ] Create `powerbi/burnsev.pbip`, with the data source as a parameterised folder path (no absolute paths to your laptop committed).
- [ ] Build the model relationships and a date table.
- [ ] Write the measures above, plus `Recovery (median)` and `Agreement` (from phase 7).
- [ ] Page 1: fire overview cards (burned ha, high severity %, unmeasured %) with a fire slicer.
- [ ] Page 2: severity breakdown by class and by index (from the phase 8 sensitivity table).
- [ ] Page 3: zone map (tract polygons coloured by high severity %) with drill-through to a zone detail page.
- [ ] Page 4: recovery curves by class, hiding months below the valid-fraction threshold.
- [ ] Page 5: caveats and uncertainty (validation results, sensitivity range, WUI note).
- [ ] Add a screenshot of each page to the README.

## Test gates

These are manual, but write them down and tick them:

- The report's total burned hectares for Palisades equals `outputs/palisades/class_areas.csv` exactly.
- Filtering to one zone gives the same hectares as `zonal_class_areas` for that zone in Python.
- High severity % at fire level ≠ the average of zone-level percentages (proves the measure weights by area).
- Opening the `.pbip` on a fresh clone with only the folder parameter changed refreshes without errors.

## Traps

- Implicit aggregation: dragging a percentage column into a visual averages it. Hide raw ratio columns and expose measures only.
- Bidirectional relationships "to make the slicer work", which silently change totals.
- Committing a `.pbix` or cached data with your local paths inside.

## Live checks (your machine)

- Power BI Desktop is Windows-only, so building and refreshing the report is entirely local.
