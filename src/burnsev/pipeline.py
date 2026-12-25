"""Phase 5: one call that runs phases 1-4 and writes the outputs.

    perimeter file --read_perimeter--> aoi (EPSG:4326), perimeter (config.crs)
    gather_items --select_scenes--> pre_items, post_items
    load_bands --> clean_pair --> dnbr --> classify ----+
    perimeter_mask(perimeter, classes) -----------------+--> class_areas
    write_cog(dnbr), write_cog(classes), write_area_csv, write_json(provenance)

This module is library code: no ``print``, no ``sys.exit``, no argument
parsing. It logs what happened and raises on bad input. The CLI decides what
a user sees.

What is done for you vs. what you write
---------------------------------------
* Done: ``Result``, ``OUTPUT_NAMES``, ``DNBR_NODATA``, ``logger``.
* YOU DECIDE: ``OVERVIEW_RESAMPLING``.
* YOU WRITE: ``read_perimeter``, ``gather_items``, ``run``.
"""
from __future__ import annotations

from csv import __version__
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import geopandas as gpd
import shapely
from pystac import item
from rasterio import mask  # noqa: F401  (you will need it)

from burnsev import stac  # call stac.search_items(...): a test spies on it
from burnsev import config
from burnsev.clean import clean_pair, read_scale_offset, valid_fraction  # noqa: F401
from burnsev.config import FireConfig
from burnsev.crs import assert_crs  # noqa: F401
from burnsev.load import load_bands  # noqa: F401
from burnsev.output import (  # noqa: F401
    build_provenance,
    package_version,
    write_area_csv,
    write_cog,
    write_json,
)
from burnsev.severity import (  # noqa: F401
    CLASS_NAMES,
    NIR,
    NODATA_CLASS,
    SWIR2,
    AreaReport,
    class_areas,
    classify,
    dnbr,
    perimeter_mask,
)

logger = logging.getLogger(__name__)

OUTPUT_NAMES = {
    "dnbr": "dnbr.tif",
    "severity": "severity.tif",
    "areas": "class_areas.csv",
    "provenance": "provenance.json",
}
DNBR_NODATA = float("nan")  # float raster: NaN is a fine nodata. Classes are not.

# --------------------------------------------------------------------------
# YOU DECIDE: overview resampling per output
# --------------------------------------------------------------------------
# Overviews are the zoomed-out copies inside a COG. Each overview pixel
# stands for a 2x2 (then 4x4, ...) block. Pick from output.RESAMPLING_NAMES.
# Same question as Phase 2: measurement or label?
OVERVIEW_RESAMPLING: dict[str, str | None] = {
    "dnbr": "average", #preserves physical meaning
    "severity": "nearest", #averaging will create fake values
}


class Result(NamedTuple):
    """What ``run`` returns: where everything went, and the headline numbers."""

    out_dir: Path
    dnbr_path: Path
    severity_path: Path
    areas_path: Path
    provenance_path: Path
    pre_ids: tuple[str, ...]
    post_ids: tuple[str, ...]
    report: AreaReport
    valid_fraction: float


# --------------------------------------------------------------------------
# YOU WRITE: 1. the perimeter, checked before anything touches the network
# --------------------------------------------------------------------------

def read_perimeter(path: str | Path, crs: str) -> tuple[gpd.GeoSeries, gpd.GeoSeries]:
    """Read a perimeter file; return ``(aoi_4326, perimeter_in_crs)``.

    ``aoi_4326`` is what Phases 1-2 take (STAC geometries are lon/lat);
    ``perimeter_in_crs`` is what ``perimeter_mask`` takes (the output grid).

    Rules (the tests check each one)
    --------------------------------
    1. Missing file -> ``FileNotFoundError`` naming the path.
    2. No CRS in the file -> ``ValueError`` saying so. Never guess
       EPSG:4326: a shapefile without its ``.prj`` could be anything.
    3. No geometries -> ``ValueError``.
    4. After converting to EPSG:4326, every coordinate must be a plausible
       lon/lat (``-180 <= lon <= 180``, ``-90 <= lat <= 90``), else
       ``ValueError`` mentioning the CRS. This catches the classic
       mislabel: UTM metres (x ~ 360000) in a file that claims EPSG:4326.
    5. Return two GeoSeries (geometry only, no attribute columns), checked
       with ``assert_crs`` against EPSG:4326 and ``crs``.

    Hints
    -----
    * ``gpd.read_file(path).geometry``; ``.crs is None`` for rule 2.
    * Check rule 4 on ``aoi.total_bounds`` BEFORE ``.to_crs(crs)``: a
      mislabelled file can make pyproj return ``inf`` or raise something
      far less helpful than your message.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Perimeter file not found: {p}")

    geom = gpd.read_file(p).geometry

    if geom.crs is None:
        raise ValueError(f"Perimeter file has no CRS: {p}")
    valid_geom = geom[~geom.is_empty & geom.notna()]
    if valid_geom.empty:
        raise ValueError(f"Perimeter file has no geometries: {p}")

    valid_geom = _repair_geometry(valid_geom, p)

    source_crs = geom.crs
    source_bounds = valid_geom.total_bounds
    if source_crs.to_epsg() == 4326:
        sminx, sminy, smaxx, smaxy = source_bounds
        if not (
            -180 <= sminx <= 180
            and -180 <= smaxx <= 180
            and -90 <= sminy <= 90
            and -90 <= smaxy <= 90
        ):
            raise ValueError(
                f"Perimeter file CRS/coordinates are not plausible lon/lat in {source_crs}: {p}"
            )
    aoi_4326 = valid_geom.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = aoi_4326.total_bounds
    if not (-180 <= minx <= 180 and -180 <= maxx <=
      180 and -90 <= miny <= 90 and -90 <= maxy <= 90):
          raise ValueError(
              f"Perimeter file CRS/coordinates are not plausible lon/lat in {source_crs}: {p}"
          )

    perimeter_in_crs = aoi_4326.to_crs(crs)
    assert_crs(aoi_4326, "EPSG:4326")
    assert_crs(perimeter_in_crs, crs)

    return aoi_4326, perimeter_in_crs


def _repair_geometry(geom: gpd.GeoSeries, path: Path) -> gpd.GeoSeries:
    """Make invalid polygons valid, with a warning naming the file.

    The real case: Palisades stores unburned islands as extra polygons on top
    of the main one ("nested shells") instead of as holes. shapely's default
    ``make_valid`` method (``linework``) rebuilds the polygons from their rings
    with an even-odd rule, so an island inside a shell becomes a hole. The
    ``structure`` method would union it back into the fire, so don't use it.
    """
    invalid = ~geom.is_valid
    if not invalid.any():
        return geom
    logger.warning(
        "%s: %d invalid perimeter geometr%s (%s); repaired with make_valid",
        path.name,
        invalid.sum(),
        "y" if invalid.sum() == 1 else "ies",
        "; ".join(shapely.is_valid_reason(geom[invalid].values)),
    )
    repaired = geom.copy()
    repaired[invalid] = [_polygonal(g) for g in shapely.make_valid(geom[invalid].values)]
    return repaired


def _polygonal(g):
    """Only the area parts: make_valid can add stray lines or points."""
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts)

# --------------------------------------------------------------------------
# YOU WRITE: 2. the candidate scenes
# --------------------------------------------------------------------------

def gather_items(config: FireConfig, aoi: gpd.GeoSeries) -> list[dict]:
    """Candidate STAC items for ``select_scenes``.

    Rules
    -----
    * ``config.items`` set -> ``stac.load_items(config.items)``. No network.
    * Otherwise two live searches, one per window, each with
      ``max_cloud=config.max_cloud``; return pre results + post results.
      Call ``stac.search_items(...)`` through the module (not
      ``from burnsev.stac import search_items``) so the test's spy sees it.
    """
    if config.items is not None:
        return stac.load_items(config.items)

    pre_results = stac.search_items(
        aoi=aoi,
        start=config.pre_window[0],
        end=config.pre_window[1],
        max_cloud=config.max_cloud,
    )
    post_results = stac.search_items(
        aoi=aoi,
        start=config.post_window[0],
        end=config.post_window[1],
        max_cloud=config.max_cloud,
    )

    return pre_results + post_results

# --------------------------------------------------------------------------
# YOU WRITE: 3. the whole run
# --------------------------------------------------------------------------

def run(config: FireConfig, *, now: datetime | None = None) -> Result:
    """Run phases 1-4 for ``config`` and write the four outputs.

    Steps
    -----
    1. ``read_perimeter(config.perimeter, config.crs)`` FIRST: bad input
       fails in milliseconds, not after a 2-minute search.
    2. ``gather_items`` -> ``stac.select_scenes`` (pass ``config.max_cloud``).
    3. ``load_bands(pre + post, aoi, crs=..., resolution=...)``. The
       Dataset must have exactly 2 time steps, else ``RuntimeError``.
    4. Scale/offset for ``NIR`` and ``SWIR2`` with ``read_scale_offset``,
       ``clean_pair(..., keep=config.keep)``, ``dnbr``,
       ``classify(..., config.thresholds)``.
    5. ``perimeter_mask(perimeter, classes)`` and ``class_areas(...,
       n_classes=len(config.thresholds) + 1)``.
    6. Write into ``config.out_dir / config.name`` (create it), file names
       from ``OUTPUT_NAMES``:
       * dNBR: nodata ``DNBR_NODATA``, overviews ``OVERVIEW_RESAMPLING["dnbr"]``
       * classes: nodata ``NODATA_CLASS``, overviews ``OVERVIEW_RESAMPLING["severity"]``
       * both COGs get tags: ``burnsev_version``, ``fire`` (the config
         name), ``pre_items`` and ``post_items`` (ids joined with ``","``),
         ``thresholds`` (``",".join(str(t) for t in ...)``); severity.tif
         also ``class_names`` (joined with ``","``).
       * ``write_area_csv``; ``write_json(build_provenance(...))`` with
         ``created = now`` or, if ``now`` is None, the current UTC time.
    7. Log at INFO: the chosen pre/post item ids, the valid fraction, the
       masked fraction and each class's hectares. Use ``logger``, never
       ``print``.
    8. Return a ``Result``.

    Rules (the tests check each one)
    --------------------------------
    * Two runs with the same config and ``now`` give identical files.
    * A second run into the same folder replaces the outputs and leaves no
      temporary files behind.
    * Bad perimeter / no usable scenes raise (``ValueError``,
      ``FileNotFoundError``, ``NoSceneError``); ``run`` never exits.
    * Nothing is created on disk before the scenes are chosen: a run that
      fails in steps 1-2 leaves no empty output folder behind.

    Hints
    -----
    * ``datetime.now(timezone.utc)``: aware, as ``build_provenance`` needs.
    * Use ``ds.isel(time=0)`` / ``ds.isel(time=1)``: Phase 2 sorted by time.
    * dNBR and classes are lazy; ``write_cog`` computes each. That means the
      S3 reads happen twice (once per COG). Fine for one fire; note it for
      the Extensions (``dask.persist`` or computing both in one
      ``dask.compute``).
    * Your Phase 4 script ``scripts/dNBR_in_vs_out.py`` already does steps
      1-5 by hand. ``run`` is that script made into a function with
      inputs from ``config`` instead of constants.
    """
    #read perimeter
    aoi, perimeter = read_perimeter(config.perimeter, config.crs)

    #gather items and select scenes
    items = gather_items(config, aoi)
    pre_items, post_items = stac.select_scenes(
        items,
        aoi,
        config.fire_start,
        config.fire_end,
        max_cloud=config.max_cloud,
    )


    if not pre_items or not post_items:
        raise ValueError(
            f"No usable scenes found for fire {config.name} "
            f"with max_cloud={config.max_cloud}"
        )

    #load bands and clean
    ds = load_bands(
        pre_items + post_items,
        aoi=aoi,
        crs=config.crs,
        resolution=config.resolution,
    )
    if "time" not in ds.dims or ds.sizes["time"] != 2:
        raise RuntimeError(
            f"Expected 2 time steps, got {ds.sizes.get('time', 0)} "
            f"for fire {config.name}"
        )
    
    pre_ds = ds.isel(time=0)
    post_ds = ds.isel(time=1)

    #apply scale/offset and clean
    nir_scale_offset = read_scale_offset(pre_items[0], NIR)
    swir2_scale_offset = read_scale_offset(pre_items[0], SWIR2)
    clean = clean_pair(
        pre_ds,
        post_ds,
        {NIR: nir_scale_offset, SWIR2: swir2_scale_offset},
        keep=config.keep,
    )

    dnbr_da = dnbr(clean.pre, clean.post)
    classes_da = classify(dnbr_da, config.thresholds)

    #Mask perimeter and compute areas
    masked_classes = perimeter_mask(perimeter, classes_da)
    n_classes = len(config.thresholds) + 1
    area_report = class_areas(classes_da, masked_classes, n_classes=n_classes)

    #Compute scalar fractions for logging and provenance.
    total_pixels = int(classes_da.size)
    valid_pixels = int(np.asarray(classes_da != NODATA_CLASS).sum())
    masked_pixels = int(np.asarray(masked_classes).sum())
    valid_fraction = float(valid_pixels / total_pixels) if total_pixels else 0.0
    masked_fraction = float(masked_pixels / total_pixels) if total_pixels else 0.0

    #Write output after steps 1-5 succeed
    out_dir = Path(config.out_dir) / config.name
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_id_tags = ",".join(sorted(item["id"] for item in pre_items))
    post_id_tags = ",".join(sorted(item["id"] for item in post_items))
    pre_ids = tuple(sorted(item["id"] for item in pre_items))
    post_ids = tuple(sorted(item["id"] for item in post_items))
    thresholds_tag = ",".join(str(t) for t in config.thresholds)

    common_tags = {
        "burnsev_version": package_version(),
        "fire": config.name,
        "pre_items": pre_id_tags,
        "post_items": post_id_tags,
        "thresholds": thresholds_tag,
    }
    severity_tags = common_tags.copy()
    severity_tags["class_names"] = ",".join(CLASS_NAMES)

    dnbr_path = out_dir / OUTPUT_NAMES["dnbr"]
    severity_path = out_dir / OUTPUT_NAMES["severity"]
    areas_path = out_dir / OUTPUT_NAMES["areas"]
    provenance_path = out_dir / OUTPUT_NAMES["provenance"]

    write_cog(
        dnbr_da,
        dnbr_path,
        nodata=DNBR_NODATA,
        overview_resampling=OVERVIEW_RESAMPLING["dnbr"],
        tags=common_tags,
    )
    write_cog(
        classes_da,
        severity_path,
        nodata=NODATA_CLASS,
        overview_resampling=OVERVIEW_RESAMPLING["severity"],
        tags=severity_tags,
    )
    write_area_csv(area_report, areas_path)

    created = now if now is not None else datetime.now(timezone.utc)    
    provenance = build_provenance(
        config=config,
        pre_items=pre_items,
        post_items=post_items,
        report=area_report,
        created=created,
        valid_fraction=valid_fraction,
    )
    write_json(provenance, provenance_path)

    #Log the results
    hectares_summary = ", ".join(
        f"{name}={ha:.2f} ha"
        for name, ha in zip(CLASS_NAMES, area_report.hectares.values())
    )
    logger.info(
        "Completed %s | pre=[%s] post=[%s] | valid=%.4f masked=%.4f | %s",
        config.name,
        pre_id_tags,
        post_id_tags,
        valid_fraction,
        masked_fraction,
        hectares_summary,
    )

    #return the structured result
    return Result(
        out_dir=out_dir,
        dnbr_path=dnbr_path,
        severity_path=severity_path,
        areas_path=areas_path,
        provenance_path=provenance_path,
        pre_ids=pre_ids,
        post_ids=post_ids,
        report=area_report,
        valid_fraction=valid_fraction,
    )