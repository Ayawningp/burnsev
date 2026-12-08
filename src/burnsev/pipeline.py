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

import logging
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd  # noqa: F401  (you will need it)

from burnsev import stac  # call stac.search_items(...): a test spies on it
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
    "dnbr": None,
    "severity": None,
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
    raise NotImplementedError("Phase 5: write read_perimeter")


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
    raise NotImplementedError("Phase 5: write gather_items")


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
    raise NotImplementedError("Phase 5: write run")
