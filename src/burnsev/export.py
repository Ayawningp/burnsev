"""Phase 9: batch results -> the star schema tables, as Parquet.

    runs --to_dim_fire / to_fact_class_area--+
    constants --to_dim_severity_class--------+--write_tables--> outputs/tables/*.parquet
              --to_dim_zone------------------+
    report --build_tables_provenance--> outputs/tables/tables_provenance.json

The ``to_*`` functions return plain DataFrames. ``schema.conform`` enforces
names, types and keys, in one place, when they are written.

What is done for you vs. what you write
---------------------------------------
* Done: constants, ``run_id``, ``to_dim_zone``, ``build_tables``.
* YOU WRITE: ``to_fact_class_area``, ``to_dim_fire``,
  ``to_dim_severity_class``, ``write_tables``, ``build_tables_provenance``.

Phase 10 adds real zones (census tracts) next to the whole-fire zone
--------------------------------------------------------------------
* Done: ``to_dim_zone(zones)``, ``used_zones``, the wiring in ``build_tables``.
* YOU WRITE: ``to_fact_zone_area``.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq  # noqa: F401  (you will need it)

from burnsev.batch import BatchReport, FireRun
from burnsev.config import FireConfig
from burnsev.output import atomic_path, package_version  # noqa: F401
from burnsev.pipeline import read_perimeter  # noqa: F401  (Phase 10: you will need it)
from burnsev.schema import TABLES, check_foreign_keys, conform  # noqa: F401
from burnsev.sensitivity import INDEX_SPECS, NOT_MEASURED  # noqa: F401
from burnsev.severity import NODATA_CLASS, perimeter_mask  # noqa: F401
from burnsev.validate import open_classes  # noqa: F401
from burnsev.zones import ZONAL_COLUMNS, zonal_class_areas

logger = logging.getLogger(__name__)

PIPELINE_INDEX = "dnbr_effis"  # what pipeline.run classifies with
WHOLE_FIRE_ZONE = "perimeter"  # zone_id of the whole-fire rows
MAX_UNZONED_FRACTION = 0.001  # warn if more of a fire than this is in no zone
TABLES_PROVENANCE = "tables_provenance.json"
FACT_COLUMNS = list(TABLES["fact_class_area"].schema.names)


def run_id(run: FireRun) -> str:
    """Short id of a run: a hash of its provenance without ``created``. Done for you.

    Same scenes, parameters, version and results -> same id, whenever it ran.
    """
    record = json.loads(run.result.provenance_path.read_text(encoding="utf-8"))
    del record["created"]
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:12]


def to_dim_zone(zones: gpd.GeoDataFrame | None = None) -> pd.DataFrame:
    """The whole-fire zone, then one row per zone in ``zones``. Done for you."""
    whole = pd.DataFrame([{"zone_id": WHOLE_FIRE_ZONE, "zone_type": "fire_perimeter",
                           "name": "Whole fire", "area_ha": float("nan")}])
    if zones is None or zones.empty:
        return whole
    return pd.concat([whole, pd.DataFrame(zones[list(whole.columns)])], ignore_index=True)


def used_zones(zones: gpd.GeoDataFrame, fact: pd.DataFrame) -> gpd.GeoDataFrame:
    """Only the zones that have rows in ``fact``. Done for you."""
    return zones[zones["zone_id"].isin(fact["zone_id"])].reset_index(drop=True)


# --------------------------------------------------------------------------
# YOU WRITE: 1. the fact table
# --------------------------------------------------------------------------

def _check_thresholds(config: FireConfig) -> None:
    """The fire's classes must be the ones ``dim_severity_class`` describes."""
    expected = tuple(INDEX_SPECS[PIPELINE_INDEX].thresholds)
    if tuple(config.thresholds) != expected:
        raise ValueError(
            f"fire {config.name!r}: thresholds {tuple(config.thresholds)} differ from "
            f"{PIPELINE_INDEX}'s {expected}"
        )


def _fact_rows(config: FireConfig, areas: pd.DataFrame) -> pd.DataFrame:
    """Add the columns one fire's ``ZONAL_COLUMNS`` rows need to be fact rows."""
    return areas.assign(
        **{
            "fire_id": config.name,
            "class_key": [f"{PIPELINE_INDEX}:{class_id}" for class_id in areas["class_id"]],
            "index": PIPELINE_INDEX,
            "resolution_m": float(config.resolution),
        }
    )[FACT_COLUMNS]


def to_fact_class_area(runs: Sequence[FireRun]) -> pd.DataFrame:
    """One row per fire and class, plus one ``NODATA_CLASS`` row per fire.

    Rules
    -----
    * Class rows: ``hectares`` from the report, ``masked_hectares = 0.0``.
      Classes that never occur keep their row, with 0.0.
    * The ``NODATA_CLASS`` row: ``hectares = 0.0``, ``masked_hectares`` =
      the report's ``masked_ha``.
    * So per fire, ``sum(hectares) + sum(masked_hectares) == perimeter_ha``.
    * ``class_key`` is ``f"{index}:{class_id}"``, ``index`` is
      ``PIPELINE_INDEX``, ``zone_id`` is ``WHOLE_FIRE_ZONE``, ``fire_id`` is
      ``config.name``, ``resolution_m`` is ``config.resolution``.
    * A run whose ``config.thresholds`` differ from
      ``INDEX_SPECS[PIPELINE_INDEX].thresholds`` -> ``ValueError`` naming the
      fire. Its class 3 isn't the class 3 the dimension describes.
    * Hectares only. No percentage column: averaging percentages over fires
      of different sizes gives a wrong number.

    Trap: take areas from ``result.report``, not from class_areas.csv, which
    is rounded to 4 decimals.
    """
    n_classes = len(INDEX_SPECS[PIPELINE_INDEX].class_names)
    frames = []
    for run in runs:
        config = run.config
        report = run.result.report
        _check_thresholds(config)
        rows = []
        for class_id in range(n_classes):  # every class, even ones that never occur
            rows.append((WHOLE_FIRE_ZONE, class_id, report.hectares.get(class_id, 0.0), 0.0))
        rows.append((WHOLE_FIRE_ZONE, NODATA_CLASS, 0.0, report.masked_ha))
        frames.append(_fact_rows(config, pd.DataFrame(rows, columns=list(ZONAL_COLUMNS))))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FACT_COLUMNS)


# --------------------------------------------------------------------------
# YOU WRITE (Phase 10): the same fact table, one level down
# --------------------------------------------------------------------------

def to_fact_zone_area(runs: Sequence[FireRun], zones: gpd.GeoDataFrame) -> pd.DataFrame:
    """``fact_class_area`` rows per fire, ZONE and class.

    Parameters
    ----------
    zones : what ``load_zones`` returned: any CRS, usually a whole state.

    Per run
    -------
    1. ``open_classes(result.severity_path)`` and
       ``read_perimeter(config.perimeter, config.crs)``.
    2. Keep only the zones that touch the perimeter, compared in the ZONES' own
       CRS. Then reproject those few to ``config.crs``.
    3. ``zonal_class_areas(..., within=perimeter_mask(...))``.
    4. Add the other columns, with the same values ``to_fact_class_area`` uses.

    Rules
    -----
    * Same columns and thresholds check as ``to_fact_class_area``.
    * Per fire and class, the zones add up to the whole-fire row wherever
      zones cover the fire. That is what drilling down in a report assumes.
    * More than ``MAX_UNZONED_FRACTION`` of a fire's ``perimeter_ha`` in no
      zone -> WARNING naming the fire and the missing hectares. Expected on the
      coast (Palisades), a mistake if it is 40%.
    * A fire no zone touches: that same warning, no rows, no error. The result
      still has all the columns.

    Think about: why filter before reprojecting, and not after? What does UTM
    zone 11 do to a tract in Maine?

    Hints
    -----
    * ``read_perimeter`` returns the perimeter twice, in 4326 and in the fire's
      CRS. Either can be reprojected to ``zones.crs``; ``.union_all()`` merges it.
    * ``run.result.report`` has ``perimeter_ha``.
    * Two rules are the same as in ``to_fact_class_area``. Move them to a small
      helper instead of copying them.
    """
    for run in runs:  # before any slow work
        _check_thresholds(run.config)

    n_classes = len(INDEX_SPECS[PIPELINE_INDEX].class_names)
    frames = []
    for run in runs:
        config = run.config
        perimeter_ha = run.result.report.perimeter_ha
        classes = open_classes(run.result.severity_path)
        _, perimeter = read_perimeter(config.perimeter, config.crs)

        # Filter in the zones' CRS: UTM distorts or fails far from its own strip.
        # One pixel wider than the perimeter, because a pixel whose centre is
        # inside can stick out into a zone the perimeter itself doesn't touch.
        reach = perimeter.buffer(config.resolution).to_crs(zones.crs).union_all()
        nearby = zones[zones.intersects(reach)]

        zoned_ha = 0.0
        if not nearby.empty:
            areas = zonal_class_areas(
                classes,
                nearby.to_crs(config.crs),
                within=perimeter_mask(perimeter, classes),
                n_classes=n_classes,
            )
            zoned_ha = float(areas["hectares"].sum() + areas["masked_hectares"].sum())
            if not areas.empty:
                frames.append(_fact_rows(config, areas))

        missing_ha = perimeter_ha - zoned_ha
        if missing_ha > MAX_UNZONED_FRACTION * perimeter_ha:
            logger.warning(
                "fire %r: %.1f of %.1f ha (%.1f%%) are in no zone",
                config.name, missing_ha, perimeter_ha, 100 * missing_ha / perimeter_ha,
            )

    if not frames:
        return pd.DataFrame(columns=FACT_COLUMNS)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# YOU WRITE: 2. the dimensions
# --------------------------------------------------------------------------

def to_dim_fire(runs: Sequence[FireRun]) -> pd.DataFrame:
    """One row per fire.

    Rules
    -----
    * ``fire_id`` = ``config.name``; ``name`` = ``config.display_name``, or
      the fire_id when that is empty.
    * ``start_date`` = ``config.fire_start`` (stays a date).
    * ``post_scene_id`` = ``result.post_ids`` joined with ``","``.
    * ``area_ha`` = the report's ``perimeter_ha``: the same total the fact
      rows add up to, not the vector area.
    * ``biome`` = ``config.biome`` ("unspecified" when the config gives none).
    """
    rows = []
    for run in runs:
        config = run.config
        result = run.result
        report = result.report
        fire_id = config.name
        name = config.display_name or fire_id
        start_date = config.fire_start
        post_scene_id = ",".join(result.post_ids)
        area_ha = report.perimeter_ha
        rows.append({
            "fire_id": fire_id,
            "name": name,
            "start_date": start_date,
            "post_scene_id": post_scene_id,
            "area_ha": float(area_ha),
            "biome": config.biome,
        })
    return pd.DataFrame(rows)


def to_dim_severity_class() -> pd.DataFrame:
    """Every class of every index in ``INDEX_SPECS``, at shift 0.

    Rules
    -----
    * All five indices, not just the pipeline's, so the Phase 8 tables can
      use this dimension too.
    * ``lower`` / ``upper``: the thresholds around the class. The lowest class
      has no lower bound and the highest no upper bound: ``None``, not
      ``-inf`` / ``inf``.
    * ``sort_order`` = position within the index, 0..n-1.
    * Per index, one last row for ``NODATA_CLASS``: name ``NOT_MEASURED``, both
      bounds ``None``, ``sort_order`` n.

    Why ``sort_order``: Power BI sorts text alphabetically, which puts "high"
    before "low".
    """
    rows = []

    for index, spec in INDEX_SPECS.items():
        thresholds = spec.thresholds
        n_classes = len(spec.class_names)
        for class_id in range(n_classes):
            lower = thresholds[class_id - 1] if class_id > 0 else None
            upper = thresholds[class_id] if class_id < n_classes - 1 else None
            rows.append({
                "class_key": f"{index}:{class_id}",
                "index": index,
                "class_id": class_id,
                "name": spec.class_names[class_id],
                "lower": lower,
                "upper": upper,
                "sort_order": class_id,
            })
        rows.append({
            "class_key": f"{index}:{NODATA_CLASS}",
            "index": index,
            "class_id": NODATA_CLASS,
            "name": NOT_MEASURED,
            "lower": None,
            "upper": None,
            "sort_order": n_classes,
        })
    return pd.DataFrame(rows)


def build_tables(
    runs: Sequence[FireRun], zones: gpd.GeoDataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """All four tables, by name. Done for you.

    With ``zones``, the fact table also gets their rows, and ``dim_zone`` the
    zones that at least one fire touches.
    """
    if not runs:
        raise ValueError("no successful runs: nothing to export")
    fact = to_fact_class_area(runs)
    if zones is not None:
        zone_fact = to_fact_zone_area(runs, zones)
        zones = used_zones(zones, zone_fact)
        if not zone_fact.empty:
            fact = pd.concat([fact, zone_fact], ignore_index=True)
    return {
        "dim_fire": to_dim_fire(runs),
        "dim_severity_class": to_dim_severity_class(),
        "dim_zone": to_dim_zone(zones),
        "fact_class_area": fact,
    }


# --------------------------------------------------------------------------
# YOU WRITE: 3. to disk
# --------------------------------------------------------------------------

def write_tables(tables: Mapping[str, pd.DataFrame], out_dir: str | Path) -> dict[str, Path]:
    """Validate ALL tables, then write each to ``out_dir/<name>.parquet``.

    Rules
    -----
    * ``conform`` every table and ``check_foreign_keys`` before the first
      write. If the last table is bad, no file has changed.
    * Each file is written through ``atomic_path``.
    * Other files in ``out_dir`` are left alone (Phases 7-8 write there too).
    * Returns ``{name: path}``. Writing the same tables twice gives files with
      identical content.

    Note: the files hold exactly this batch. Run it with one config and
    ``dim_fire`` has one fire, whatever was there before.

    Hint: ``pq.write_table(table, tmp)`` keeps the declared types. Going back
    through ``df.to_parquet`` would let pandas choose them again.
    """
    out_dir = Path(out_dir)
    # Validate everything first: conform returns typed pa.Tables, keep them
    typed = {name: conform(df, name) for name, df in tables.items()}
    check_foreign_keys(typed)

    paths: dict[str, Path] = {}
    for name, table in typed.items():
        path = out_dir / f"{name}.parquet"
        with atomic_path(path) as tmp:
            pq.write_table(table, tmp)
        paths[name] = path
    return paths


def build_tables_provenance(report: BatchReport, tables: Mapping[str, pd.DataFrame]) -> dict:
    """Which runs fed which table. Pure, apart from ``run_id`` reading files.

    Exact shape (the tests check it)::

        {
          "burnsev_version": package_version(),
          "runs": {fire_id: run_id(run), ...},
          "tables": {name: {"rows": 12, "run_ids": [sorted run ids]}, ...},
          "failures": [{"config": "broken.toml", "error": "ValueError: ..."}, ...],
        }

    Rules
    -----
    * ``run_ids`` lists the runs whose ``fire_id`` is in that table; ``[]`` for
      a table without a ``fire_id`` column.
    * ``config`` is the file name only, not the full path (same reason as
      ``perimeter_file`` in Phase 5).
    * JSON types only, and no timestamp: an identical batch gives an identical
      file.
    """
    runs = {run.config.name: run_id(run) for run in report.runs}
    tables_prov = {}
    for name, df in tables.items():
        if "fire_id" in df.columns:
            # One id per fire, not per row: a fact table has 6 rows per fire
            run_ids = sorted({runs[fire_id] for fire_id in df["fire_id"].unique()})
        else:
            run_ids = []
        tables_prov[name] = {"rows": len(df), "run_ids": run_ids}

    failures = [{"config": f.config_path.name, "error": f.error} for f in report.failures]

    return {
        "burnsev_version": package_version(),
        "runs": runs,
        "tables": tables_prov,
        "failures": failures,
    }
