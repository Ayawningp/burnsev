"""Phase 6: the few helpers the demo notebook needs.

The notebook is the shop window, not the workshop: a test gate forbids it
from defining functions. Anything it needs that is more than one library
call lives here, where it is tested.

    run(config) -> out_dir --read_outputs--> Outputs(dnbr, severity, areas, provenance)
    any GeoTIFF --read_raster--> DataArray with its grid (e.g. an official map)
    raster_extent(da)    -> imshow(..., extent=...) in map coordinates
    severity_style()     -> (cmap, norm): one colour per class, nodata transparent
    load_bands(..., bands=TRUE_COLOUR_BANDS) --rgb_composite--> (y, x, band) image

What is done for you vs. what you write
---------------------------------------
* Done: ``TRUE_COLOUR_BANDS``, ``TRUE_COLOUR_RESAMPLING``,
  ``SEVERITY_COLOURS``, ``Outputs``.
* YOU DECIDE: ``RGB_MAX_REFLECTANCE``.
* YOU WRITE: ``read_raster``, ``read_outputs``, ``raster_extent``,
  ``severity_style``, ``rgb_composite``.

Unlike Phases 2-4, these may compute: everything here feeds a plot or a
table, and the outputs are small (one band of one fire).
"""
from __future__ import annotations

import json  # noqa: F401  (you will need it)
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import numpy as np  # noqa: F401  (you will need it)
import pandas as pd
import rasterio  # noqa: F401  (you will need it)
import xarray as xr

import odc.geo.xr  # noqa: F401  (registers the .odc accessor; wrap_xr lives here)
from odc.geo.geobox import GeoBox  # noqa: F401  (you will need it)

from burnsev.clean import to_reflectance  # noqa: F401  (reuse it: don't redo Phase 3)
from burnsev.output import CSV_COLUMNS  # noqa: F401
from burnsev.pipeline import OUTPUT_NAMES  # noqa: F401
from burnsev.severity import CLASS_NAMES, NODATA_CLASS  # noqa: F401

TRUE_COLOUR_BANDS = ("red", "green", "blue")  # B04, B03, B02: 10 m bands
# Loaded onto the 20 m pipeline grid, so each output pixel covers 2x2 source
# pixels: going coarser, "average" uses all four instead of picking one.
TRUE_COLOUR_RESAMPLING = {band: "average" for band in TRUE_COLOUR_BANDS}

# One colour per class, in CLASS_NAMES order: light to dark so the order
# reads without a legend, and distinguishable for common colour-vision
# deficiencies. Unburned is grey-green so it recedes behind the burn.
SEVERITY_COLOURS = (
    "#a6bf9a",  # 0 unburned_or_regrowth
    "#fee391",  # 1 low
    "#fdae61",  # 2 moderate_low
    "#e5542a",  # 3 moderate_high
    "#7f0000",  # 4 high
)

# --------------------------------------------------------------------------
# YOU DECIDE: the true-colour stretch
# --------------------------------------------------------------------------
# Land reflects little visible light: vegetation sits around 0.02-0.10 in
# red/blue, bare soil and ash up to ~0.25. Mapping 0..1 reflectance straight
# to 0..1 brightness gives a near-black picture, so divide by a ceiling and
# clip. Which ceiling makes both dates readable without blowing out the
# post-fire scar? (Try a couple of values on the live run.) Why must the
# pre and post images share ONE fixed ceiling, rather than each getting its
# own 2-98 percentile stretch?
RGB_MAX_REFLECTANCE: float | None = 0.25  # YOU DECIDE: the true-colour stretch


class Outputs(NamedTuple):
    """What ``read_outputs`` returns: the four Phase 5 files, read back."""

    dnbr: xr.DataArray       # float32, NaN = no measurement
    severity: xr.DataArray   # uint8, NODATA_CLASS = no measurement
    areas: pd.DataFrame      # class_areas.csv, columns CSV_COLUMNS
    provenance: dict         # provenance.json


# --------------------------------------------------------------------------
# YOU WRITE: 1. any single-band GeoTIFF -> DataArray on its grid
# --------------------------------------------------------------------------

def read_raster(path: str | Path) -> xr.DataArray:
    """Read band 1 of a GeoTIFF into a DataArray that carries its grid.

    Rules (the tests check each one)
    --------------------------------
    1. Missing file -> ``FileNotFoundError`` naming the path.
    2. No CRS -> ``ValueError``. (Same reason as ``read_perimeter``: never
       guess.)
    3. More than one band -> ``ValueError``: this helper is for single-band
       products; say how many bands there were.
    4. Return a 2-D ``(y, x)`` DataArray: the file's dtype, its exact CRS
       and transform (``da.odc.geobox`` equals the file's grid), and
       ``attrs["nodata"]`` = the file's nodata value (``None`` if unset).
       Values are NOT masked: a uint8 class raster cannot hold NaN.
    5. Eager (NumPy-backed) and the file is closed when you return.

    Hints
    -----
    * ``GeoBox(src.shape, src.transform, src.crs)`` and
      ``odc.geo.xr.wrap_xr(array, geobox, nodata=...)``. Check what
      ``wrap_xr`` puts in ``attrs`` for you.
    * ``src.count`` is the number of bands.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"Missing CRS in {path}")
        if src.count != 1:
            raise ValueError(f"Expected 1 band, found {src.count} in {path}")
        array = src.read(1)  # Read the first band
        geobox = GeoBox(src.shape, src.transform, src.crs)
        nodata = src.nodata

    return odc.geo.xr.wrap_xr(array, geobox, nodata=nodata)


# --------------------------------------------------------------------------
# YOU WRITE: 2. a finished run, read back from disk
# --------------------------------------------------------------------------

def read_outputs(out_dir: str | Path) -> Outputs:
    """Read the four files ``pipeline.run`` wrote into ``out_dir``.

    The notebook plots from these files, not from ``Result``'s in-memory
    objects: that proves the outputs alone are enough for someone else.

    Rules
    -----
    * File names from ``OUTPUT_NAMES``. Any missing -> ``FileNotFoundError``
      naming it.
    * ``dnbr`` float32 with NaN as nodata; ``severity`` uint8 with
      ``attrs["nodata"] == NODATA_CLASS``. Anything else -> ``ValueError``
      (a wrong dtype here means the writer changed).
    * ``dnbr`` and ``severity`` on the same grid (``.odc.geobox``), else
      ``ValueError``.
    * Both COGs' ``fire`` tag must equal ``provenance["fire"]["name"]``,
      else ``ValueError``: files from two different runs in one folder.
    * ``areas``: the CSV as a DataFrame, columns exactly ``CSV_COLUMNS``,
      ``class`` as int.

    Hints
    -----
    * ``read_raster`` for both COGs; ``src.tags()["fire"]`` for the tag.
    * ``pd.read_csv``; ``json.loads(path.read_text(encoding="utf-8"))``.
    """
    out_path = Path(out_dir)

    # 1. Verify all expected output files exist (supports dict, tuple, or list)
    filenames = (
        list(OUTPUT_NAMES.values())
        if isinstance(OUTPUT_NAMES, dict)
        else list(OUTPUT_NAMES)
    )

    paths = {}
    for filename in filenames:
        file_path = out_path / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing output file: {file_path}")

        if "dnbr" in filename:
            paths["dnbr"] = file_path
        elif "severity" in filename:
            paths["severity"] = file_path
        elif filename.endswith(".csv"):
            paths["areas"] = file_path
        elif filename.endswith(".json"):
            paths["provenance"] = file_path

    # 2. Load provenance JSON
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    expected_fire = provenance["fire"]["name"]

    # 3. Read COGs and validate tags
    dnbr = read_raster(paths["dnbr"])
    severity = read_raster(paths["severity"])

    with rasterio.open(paths["dnbr"]) as src:
        dnbr_fire = src.tags().get("fire")
    with rasterio.open(paths["severity"]) as src:
        severity_fire = src.tags().get("fire")

    if dnbr_fire != expected_fire:
        raise ValueError(
            f"dNBR fire tag {dnbr_fire!r} does not match provenance {expected_fire!r}"
        )
    if severity_fire != expected_fire:
        raise ValueError(
            f"Severity fire tag {severity_fire!r} does not match provenance {expected_fire!r}"
        )

    # 4. Validate dtypes, nodata attributes, and grid alignment
    if dnbr.dtype != np.float32:
        raise ValueError(f"Expected dnbr dtype float32, got {dnbr.dtype}")
    dnbr_nodata = dnbr.attrs.get("nodata")
    if dnbr_nodata is None or not np.isnan(dnbr_nodata):
        raise ValueError(f"Expected dnbr nodata to be NaN, got {dnbr_nodata!r}")

    if severity.dtype != np.uint8:
        raise ValueError(f"Expected severity dtype uint8, got {severity.dtype}")
    if severity.attrs.get("nodata") != NODATA_CLASS:
        raise ValueError(
            f"Expected severity nodata {NODATA_CLASS}, got {severity.attrs.get('nodata')!r}"
        )

    if dnbr.odc.geobox != severity.odc.geobox:
        raise ValueError("dnbr and severity are not on the same grid (.odc.geobox)")

    # 5. Read and validate areas CSV
    areas = pd.read_csv(paths["areas"])
    if tuple(areas.columns) != tuple(CSV_COLUMNS):
        raise ValueError(
            f"Expected CSV columns {list(CSV_COLUMNS)}, got {list(areas.columns)}"
        )
    areas["class"] = areas["class"].astype(int)

    return Outputs(
        dnbr=dnbr,
        severity=severity,
        areas=areas,
        provenance=provenance,
    )

# --------------------------------------------------------------------------
# YOU WRITE: 3. where the image goes on the map
# --------------------------------------------------------------------------

def raster_extent(da: xr.DataArray) -> tuple[float, float, float, float]:
    """``(left, right, bottom, top)`` for ``plt.imshow(..., extent=...)``.

    With this, the image sits in map coordinates (metres in UTM), so a
    perimeter drawn with ``gdf.plot(ax=ax)`` in the same CRS lands on top.

    Rules
    -----
    * From ``da.odc.geobox``'s affine transform. No CRS -> ``ValueError``.
    * The extent is the OUTER EDGES of the edge pixels, not the pixel
      centres in ``da.x`` / ``da.y``. (The test checks the half-pixel.)
    * North-up only: a rotated/sheared transform (``b`` or ``d`` != 0) or a
      south-up one (``e > 0``) -> ``ValueError``. ``imshow`` cannot draw
      those correctly with an extent.
    * Return plain Python floats.

    Hint: Phase 0's affine maths, with (col, row) = (0, 0) and (w, h).
    """
    #check that the DataArray has a geobox
    if da.odc.geobox is None:
        raise ValueError("DataArray has no geobox (.odc.geobox is None)")

    #get the affine transform from the geobox
    transform = da.odc.geobox.transform
    if transform.b != 0 or transform.d != 0:
        raise ValueError("Rotated/sheared transform not supported for extent")
    if transform.e > 0:
        raise ValueError("South-up transform not supported for extent")

    #affine transform parameters: a, b, c, d, e, f
    # a: pixel width, b: row rotation (0 if north-up), c: x-coordinate of upper-left corner
    # d: column rotation (0 if north-up), e: pixel height (negative if north-up), f: y-coordinate of upper-left corner
    height, width = da.odc.geobox.shape
    left = transform.c
    right = transform.c + width * transform.a
    top = transform.f
    bottom = transform.f + height * transform.e

    return float(left), float(right), float(bottom), float(top)


# --------------------------------------------------------------------------
# YOU WRITE: 4. colours for ordered classes
# --------------------------------------------------------------------------

def severity_style(
    colours: Sequence[str] = SEVERITY_COLOURS,
):
    """``(cmap, norm)`` that paint class ``k`` exactly ``colours[k]``.

    Use: ``ax.imshow(classes, cmap=cmap, norm=norm, interpolation="nearest")``.

    Rules
    -----
    * Fewer than 2 colours -> ``ValueError``.
    * ``cmap`` is a ``matplotlib.colors.ListedColormap``; ``norm`` a
      ``BoundaryNorm`` with one bin per integer class, so ``cmap(norm(k))``
      is ``colours[k]`` for every ``k`` in ``0..len(colours)-1``.
    * Anything above the last class (``NODATA_CLASS`` = 255) and masked/NaN
      pixels are fully transparent (alpha 0): "not measured" must never
      look like a class.

    Hints
    -----
    * Bin edges at ``-0.5, 0.5, ..., n-0.5``: why not ``0, 1, ..., n``?
    * ``cmap.with_extremes(over=..., bad=...)``; ``(0, 0, 0, 0)`` is
      transparent. ``BoundaryNorm`` maps values past the last edge to
      "over" only if you ask it to: read its ``extend`` argument, and
      the error it gives about ``ncolors`` when you do.
    * Import matplotlib inside the function, so ``import burnsev.viz``
      does not drag in a plotting library for non-plot uses.
    """
    import matplotlib.colors as mcolors
    if colours is None or len(colours) < 2:
        raise ValueError("At least two colours are required")

    n = len(colours)
    transparent = (0.0, 0.0, 0.0, 0.0)

    cmap = mcolors.ListedColormap(list(colours)).with_extremes(
        over=transparent,
        bad=transparent,
    )
    boundaries = [i - 0.5 for i in range(n + 1)]
    norm = mcolors.BoundaryNorm(boundaries, ncolors=n + 1, extend="max")

    return cmap, norm


# --------------------------------------------------------------------------
# YOU WRITE: 5. a true-colour picture from raw digital numbers
# --------------------------------------------------------------------------

def rgb_composite(
    ds: xr.Dataset,
    scale_offset: Mapping[str, tuple[float, float]],
    *,
    max_reflectance: float | None = None,
    nodata: int = 0,
    bands: Sequence[str] = TRUE_COLOUR_BANDS,
) -> xr.DataArray:
    """One date's raw red/green/blue DNs -> a ``(y, x, band)`` image in 0..1.

    ``ds`` is ONE time step of
    ``load_bands(items, aoi, bands=TRUE_COLOUR_BANDS, resampling=TRUE_COLOUR_RESAMPLING)``.

    Rules
    -----
    * ``ds`` with a ``time`` dimension -> ``ValueError`` (pick one date
      first with ``.isel(time=...)``).
    * A band missing from ``ds`` or from ``scale_offset`` -> ``ValueError``
      naming it.
    * ``max_reflectance`` None -> ``RGB_MAX_REFLECTANCE``; still None, or
      <= 0 -> ``ValueError``.
    * Each band: ``to_reflectance`` (Phase 3: so float input raises
      ``TypeError``), divided by ``max_reflectance``, clipped to [0, 1].
      NaN stays NaN (``imshow`` draws it transparent).
    * Output float32 with dims exactly ``("y", "x", "band")`` and a
      ``band`` coordinate equal to ``bands`` in order: that is the layout
      ``imshow`` wants. Same grid as ``ds``.

    Hint: ``xr.concat([...], dim=pd.Index(bands, name="band"))`` then
    ``.transpose("y", "x", "band")``.
    """
    if "time" in ds.dims:
        raise ValueError("Input dataset has a time dimension; pick one date first")
    
    for band in bands:
        if band not in ds:
            raise ValueError(f"Band {band} missing from dataset")
        if band not in scale_offset:
            raise ValueError(f"Band {band} missing from scale_offset")

    if max_reflectance is None:
        max_reflectance = RGB_MAX_REFLECTANCE
    if max_reflectance is None or max_reflectance <= 0:
        raise ValueError("max_reflectance must be a positive number")

    layers = []
    for band in bands:
        scale, offset = scale_offset[band]
        reflectance = to_reflectance(ds[band], scale, offset, nodata)
        reflectance /= max_reflectance
        reflectance = reflectance.clip(0, 1)
        layers.append(reflectance)

    rgb = xr.concat(layers, dim=pd.Index(bands, name="band")).transpose("y", "x", "band").astype(np.float32)
    return rgb.transpose("y", "x", "band").astype(np.float32)
    

    
