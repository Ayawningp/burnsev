"""Phase 5: writing outputs someone else can open, trust and reproduce.

One run writes four files into ``out_dir / fire``:

    dnbr.tif           float32 COG, NaN where unmeasurable
    severity.tif       uint8 COG, classes 0..4, nodata 255
    class_areas.csv    hectares per class inside the perimeter
    provenance.json    which scenes, which parameters, which version, when

Every file is written atomically: to a temporary file in the same folder,
then renamed over the target. A run that crashes halfway leaves the previous
outputs intact instead of a half-written file that looks fine.

These functions are sinks: they are allowed (and expected) to compute.

What is done for you vs. what you write
---------------------------------------
* Done: ``RESAMPLING_NAMES``, ``package_version``, ``file_sha256``.
* YOU WRITE: ``atomic_path``, ``write_cog``, ``write_area_csv``,
  ``build_provenance``, ``write_json``.
"""
from __future__ import annotations

import math
import os
import tempfile
import contextlib
import hashlib
from datetime import datetime
from importlib.metadata import version as _dist_version
from pathlib import Path
from typing import Iterator, Mapping, Sequence
import csv
import json

import numpy as np  # noqa: F401  (you will need it)
import rasterio  # noqa: F401  (you will need it)
import xarray as xr

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)

from burnsev.config import FireConfig
from burnsev.severity import CLASS_NAMES, NODATA_CLASS, AreaReport  # noqa: F401
from burnsev.stac import COLLECTION, acquisition_date  # noqa: F401

# Overview resampling methods GDAL's COG driver accepts.
RESAMPLING_NAMES = (
    "nearest", "mode", "average", "rms", "bilinear", "cubic", "cubicspline", "lanczos",
)


# --------------------------------------------------------------------------
# Helpers (done for you)
# --------------------------------------------------------------------------

def package_version() -> str:
    """Installed burnsev version, from the package metadata (pyproject.toml)."""
    return _dist_version("burnsev")


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 of a file's bytes: proves which perimeter file was used."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# YOU WRITE: 1. write-then-rename
# --------------------------------------------------------------------------

@contextlib.contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield a temporary path; move it onto ``path`` only if the block succeeds.

    Usage::

        with atomic_path("out/severity.tif") as tmp:
            write_something(tmp)
        # now out/severity.tif is the new file, complete

    Rules
    -----
    * The temporary file is in the SAME directory as ``path``:
      ``os.replace`` is only atomic within one filesystem.
    * Missing parent directories are created.
    * Block succeeds -> ``os.replace(tmp, path)``, overwriting any old file.
    * Block raises -> the temporary file is removed (if it exists), the
      exception propagates unchanged, and ``path`` is untouched.
    * Either way, no temporary file is left behind.

    Hints
    -----
    * ``tempfile.mkstemp(dir=..., prefix=..., suffix=".tmp")`` creates the
      file and returns ``(fd, name)``. Close ``fd`` straight away with
      ``os.close``: on Windows a file you still hold open can't be reopened
      by GDAL or replaced.
    * Shape: ``try: yield tmp`` / ``except BaseException: remove; raise`` /
      ``else: os.replace(...)``. Why ``BaseException`` and not
      ``Exception``? (Think Ctrl+C during a long write.)
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir= target.parent,
        prefix= f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        yield tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    else:
        os.replace(tmp_path, target)



# --------------------------------------------------------------------------
# YOU WRITE: 2. a raster someone can stream
# --------------------------------------------------------------------------

def write_cog(
    da: xr.DataArray,
    path: str | Path,
    *,
    nodata: int | float,
    overview_resampling: str,
    tags: Mapping[str, object] | None = None,
    blocksize: int = 512,
) -> Path:
    """Compute ``da`` and write it as a single-band Cloud-Optimized GeoTIFF.

    Rules (the tests check each one)
    --------------------------------
    1. ``da`` must be 2-D with an ``.odc.geobox``, else ``ValueError``. A
       ``(time, y, x)`` array here means an ``.isel(time=...)`` is missing.
    2. dtype must be integer or float, else ``TypeError`` (bool can't be a
       GeoTIFF band; cast a mask to uint8 first).
    3. ``nodata`` is required and must fit the dtype, else ``ValueError``:
       * integer dtype: a whole number inside ``np.iinfo(dtype)``. NaN is
         refused. This is the Phase 5 trap: classes written as float with
         NaN nodata get misread by tools that expect integer classes.
       * float dtype: any float, NaN included. NaN pixels are written as
         ``nodata`` (so with ``nodata=-9999.0`` they read back as -9999).
    4. ``overview_resampling`` has NO default and must be one of
       ``RESAMPLING_NAMES``, else ``ValueError``. Same question as Phase 2's
       ``RESAMPLING``: is the band a measurement or a label? GDAL's own
       default (cubic) would invent class 2 between classes 1 and 3.
    5. CRS, transform and shape come from ``da.odc.geobox``; reading the
       file back gives exactly those, the same dtype and nodata, and the
       same values.
    6. ``tags``: written as GDAL metadata with values converted by
       ``str()``; ``src.tags()`` returns them.
    7. Written through ``atomic_path``: a failure while computing or
       writing leaves any existing file at ``path`` untouched.
    8. Returns ``Path(path)``. ``da`` is not modified.

    Hints
    -----
    * Compute first (``np.asarray(da.values)``), then open the file. If the
      read from S3 fails, you have not created anything yet.
    * Keep a NaN-aware copy for floats: ``np.where(np.isnan(arr), nodata, arr)``
      (only when ``nodata`` is not NaN itself). Then cast back to
      ``da.dtype``: ``np.where`` can silently upcast float32 to float64.
    * The write::

          rasterio.open(tmp, "w", driver="COG", height=..., width=..., count=1,
                        dtype=..., crs=gbox.crs.to_wkt(), transform=gbox.affine,
                        nodata=nodata, blocksize=blocksize,
                        overview_resampling=overview_resampling, compress="deflate")

      then ``dst.write(arr, 1)`` and ``dst.update_tags(**...)``.
    * GDAL's COG driver builds the overviews itself, halving until the image
      is smaller than ``blocksize``. You do not call ``build_overviews``.
      (rasterio writes COGs through an in-memory copy, which is fine at
      this size; a continent-sized raster would be written window by
      window to a tiled GTiff, then converted.)
    * ``np.iinfo`` only accepts integer dtypes; ``np.issubdtype(dtype,
      np.integer)`` / ``np.floating`` tell you which branch you're in.
      Note ``np.issubdtype(np.bool_, np.integer)`` is False.
    """

    #Validate 2-d shape
    if da.ndim != 2:
        raise ValueError(f"Expected a 2-D DataArray, got {da.ndim}-D {da.dims}")
    gbox = getattr(da.odc, "geobox", None)
    if gbox is None:
        raise ValueError("DataArray must have an .odc.geobox")

    #dtype must be int or flt
    dtype = da.dtype
    is_int = np.issubdtype(dtype, np.integer)
    is_float = np.issubdtype(dtype, np.floating)
    if not (is_int or is_float):
        raise TypeError(f"Unsupported dtype {dtype!r}; expected integer or float")

    #validate nodata with dtype
    if isinstance(nodata, bool) or not isinstance(nodata, (int, float, np.number)):
        raise ValueError(f"nodata must be a real number, got {nodata!r}")

    if is_int:
        if math.isnan(nodata) or math.isinf(nodata):
            raise ValueError(f"Integer dtype {dtype} cannot use nodata={nodata!r}")
        if isinstance(nodata, (float, np.floating)) and not float(nodata).is_integer():
            raise ValueError(f"Integer dtype {dtype} requires a whole-number nodata, got {nodata!r}")
        info = np.iinfo(dtype)
        nodata_int = int(nodata)
        if not (info.min <= nodata_int <= info.max):
            raise ValueError(
                f"nodata={nodata!r} is outside range [{info.min}, {info.max}] for {dtype}"
            )
        clean_nodata: int | float = nodata_int
    else:
        clean_nodata = float(nodata)

    #validate overview_resampling
    if overview_resampling not in RESAMPLING_NAMES:
        raise ValueError(
            f"Unknown overview_resampling {overview_resampling!r}; expected one of {RESAMPLING_NAMES}"
        )

    #compute array shape without mutating
    arr = np.asarray(da.values)
    if is_float and not math.isnan(clean_nodata):
        arr = np.where(np.isnan(arr), clean_nodata, arr).astype(dtype, copy=False)
    else:
        arr = arr.astype(dtype, copy=False)

    #write atomically via cog driver
    target = Path(path)
    with atomic_path(target) as tmp:
        with rasterio.open(
            tmp,
            "w",
            driver="COG",
            height=gbox.shape[0],
            width=gbox.shape[1],
            count=1,
            dtype=dtype,
            crs=gbox.crs.to_wkt(),
            transform=gbox.affine,
            nodata=clean_nodata,
            blocksize=blocksize,
            overview_resampling=overview_resampling,
            compress="deflate",
        ) as dst:
            dst.write(arr, 1)
            if tags:
                dst.update_tags(**{str(k): str(v) for k, v in tags.items()})

    return target

# --------------------------------------------------------------------------
# YOU WRITE: 3. the area table
# --------------------------------------------------------------------------

CSV_COLUMNS = ("class", "name", "hectares", "fraction_of_perimeter")


def write_area_csv(
    report: AreaReport,
    path: str | Path,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    """Write Phase 4's ``AreaReport`` as a small CSV.

    Format::

        class,name,hectares,fraction_of_perimeter
        0,unburned_or_regrowth,123.4000,0.0151
        ...
        4,high,456.7000,0.0560
        255,not_measured,89.1200,0.0109

    Rules
    -----
    * Header ``CSV_COLUMNS``, then one row per class in order 0..n-1,
      then a last row for ``NODATA_CLASS`` named ``not_measured`` with
      ``masked_ha`` and ``masked_fraction``.
    * ``len(class_names)`` must equal ``len(report.hectares)``, else
      ``ValueError`` (custom thresholds need custom names).
    * fraction = hectares / ``perimeter_ha``; the fractions sum to 1.
    * Numbers formatted with exactly 4 decimals (``f"{x:.4f}"``): stable
      text, so two runs give byte-identical files and git diffs stay
      readable.
    * ``"\\n"`` line endings on every OS, UTF-8. Atomic. Returns ``Path(path)``.

    Hints
    -----
    * ``open(tmp, "w", newline="", encoding="utf-8")`` and
      ``csv.writer(f, lineterminator="\\n")``. The csv module's default
      terminator is ``"\\r\\n"``; ``newline=""`` stops Windows adding
      another ``\\r`` on top.
    """
    if len(class_names) != len(report.hectares):
        raise ValueError(
            f"len(class_names)={len(class_names)} != len(report.hectares)={len(report.hectares)}"
        )

    target = Path(path)
    with atomic_path(target) as tmp:
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            for cls_id, name in enumerate(class_names):
                ha = float(report.hectares[cls_id])
                frac = ha / report.perimeter_ha
                writer.writerow([cls_id, name, f"{ha:.4f}", f"{frac:.4f}"])
            writer.writerow(
                [
                    NODATA_CLASS,
                    "not_measured",
                    f"{report.masked_ha:.4f}",
                    f"{report.masked_fraction:.4f}",
                ]
            )

    return target


# --------------------------------------------------------------------------
# YOU WRITE: 4. provenance
# --------------------------------------------------------------------------

def build_provenance(
    config: FireConfig,
    pre_items: Sequence[dict],
    post_items: Sequence[dict],
    report: AreaReport,
    *,
    valid_fraction: float,
    created: datetime,
    version: str | None = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict:
    """Everything needed to trace a number in the outputs back to its inputs.

    Pure: no clock (``created`` is passed in), no network, items not mutated.
    Same arguments -> equal dict.

    Exact shape (the tests check it)::

        {
          "burnsev_version": version or package_version(),
          "created": created.isoformat(),
          "fire": {
            "name": ..., "fire_start": "2025-01-07", "fire_end": "2025-01-31",
            "perimeter_file": <file name only, e.g. "perimeter.geojson">,
            "perimeter_sha256": file_sha256(config.perimeter),
          },
          "scenes": {
            "collection": COLLECTION,
            "pre": [sorted item ids], "post": [sorted item ids],
            "pre_date": "2024-12-28", "post_date": "2025-02-06",
          },
          "parameters": {
            "thresholds": [...], "scl_keep": [...], "crs": "EPSG:32611",
            "resolution": 20.0, "max_cloud": 20.0,
          },
          "results": {
            "valid_fraction": ..., "perimeter_ha": ..., "masked_ha": ...,
            "masked_fraction": ...,
            "hectares": {class_name: ha, ...},
          },
        }

    Rules
    -----
    * ``created`` must be timezone-aware, else ``ValueError``: a naive time
      in a provenance record is ambiguous by up to a day.
    * ``pre_items`` and ``post_items`` non-empty, else ``ValueError``.
    * Only JSON types in the result (str, int, float, bool, list, dict):
      no ``date``, ``Path``, tuple or numpy scalar. ``json.dumps`` must
      round-trip it to an equal dict.

    Hints
    -----
    * Why the file name and a hash rather than the full path? The full
      path leaks ``C:\\Users\\...`` and differs on every machine; the hash
      proves it was the same perimeter even if the file was renamed.
    * ``acquisition_date(item)`` from Phase 1 gives each item's date; all
      items in a group share one.
    """
    #timezone aware check
    if created.tzinfo is None or created.tzinfo.utcoffset(created) is None:
        raise ValueError(f"created must be timezone-aware, got {created!r}")

    #pre/post non-empty check
    if not pre_items or not post_items:
        raise ValueError("pre_items and post_items must be non-empty")

    #area check
    if len(class_names) != len(report.hectares):
        raise ValueError(
            f"len(class_names)={len(class_names)} != len(report.hectares)={len(report.hectares)}"
        )

    #create pre and post items
    pre_ids = sorted(item["id"] for item in pre_items)
    post_ids = sorted(item["id"] for item in post_items)

    return {
        "burnsev_version": version or package_version(),
        "created": created.isoformat(),
        "fire": {
            "name": config.name,
            "fire_start": config.fire_start.isoformat(),
            "fire_end": config.fire_end.isoformat(),
            "perimeter_file": Path(config.perimeter).name,
            "perimeter_sha256": file_sha256(config.perimeter),
        },
          "scenes": {
            "collection": COLLECTION,
            "pre": pre_ids,
            "post": post_ids,
            "pre_date": acquisition_date(pre_items[0]).isoformat(),
            "post_date": acquisition_date(post_items[0]).isoformat(),
        },
        "parameters": {
            "thresholds": list(config.thresholds),
            "scl_keep": list(config.keep),
            "crs": str(config.crs),
            "resolution": float(config.resolution),
            "max_cloud": float(config.max_cloud),
        },
        "results": {
            "valid_fraction": float(valid_fraction),
            "perimeter_ha": float(report.perimeter_ha),
            "masked_ha": float(report.masked_ha),
            "masked_fraction": float(report.masked_fraction),
            "hectares": {
                name: float(report.hectares[class_id])
                for class_id, name in enumerate(class_names)
            },
        },
    }


def write_json(obj: dict, path: str | Path) -> Path:
    """Write ``obj`` as stable, human-readable JSON. Atomic.

    Rules
    -----
    * ``indent=2``, ``sort_keys=True``, UTF-8, one trailing ``"\\n"``,
      ``"\\n"`` line endings on every OS.
    * Writing the same ``obj`` twice gives byte-identical files.
    * Returns ``Path(path)``.
    """
    target = Path(path)

    with atomic_path(path) as tmp:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")

    return target