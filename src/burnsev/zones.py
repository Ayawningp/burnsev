"""Phase 10: zonal statistics. "Where did it burn, by neighbourhood?"

    zone file --load_zones--> zones (any CRS) --.to_crs(raster's)--+
    severity classes ----------------------------------------------+--zonal_class_areas--> hectares
    perimeter_mask (``within``) -----------------------------------+
    zones --export_display_geometry--> GeoJSON for a map (EPSG:4326)

A zone is a cookie cutter: for each cutter, add up the area of each class
inside it. The only hard part is the pixels a zone boundary runs through.

    method="centre"  all or nothing: the pixel belongs to the zone its centre
                     is in. Fast, and wrong by up to half a pixel along edges.
    method="exact"   each pixel counts by the fraction of its area inside the
                     zone. Two neighbours share an edge pixel, e.g. 0.3 + 0.7.

Three decisions that differ from the issue text, and why
--------------------------------------------------------
* No ``exactextract``. It has no wheel for Python 3.15, and a hand-written
  version is short (see ``pixel_weights``). If it is installed, one test
  compares your weights with it. It also skips NoData pixels without a word,
  which would lose the "not measured" hectares.
* Zones are not cut with the perimeter polygon. ``within`` takes the
  ``perimeter_mask`` raster from Phase 4 instead, so the zones of a fire add
  up to exactly the total Phase 9 exported. Cutting vectors would give
  a slightly different total, and a dashboard whose parts don't match.
* Each zone keeps its whole area (``area_ha``), not only the burned part:
  "% of tract burned" needs both, and it is a measure, not a column.

What is done for you vs. what you write
---------------------------------------
* Done: constants, ``PixelWeights``, ``pixel_boxes``.
* YOU WRITE: ``load_zones``, ``pixel_weights``, ``zonal_class_areas``,
  ``export_display_geometry`` (and ``to_fact_zone_area`` in export.py).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features  # noqa: F401  (you will need it)
import shapely
import xarray as xr
from odc.geo.geobox import GeoBox

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)

from burnsev.crs import CRSMismatchError, assert_crs  # noqa: F401  (you will need them)
from burnsev.output import atomic_path  # noqa: F401
from burnsev.pipeline import _polygonal
from burnsev.severity import EFFIS_THRESHOLDS, NODATA_CLASS  # noqa: F401

logger = logging.getLogger(__name__)

METHODS = ("exact", "centre")
EQUAL_AREA_CRS = "EPSG:5070"  # metres; areas are true anywhere in the lower 48 states
DISPLAY_CRS = "EPSG:4326"     # what web maps and Power BI expect

ZONE_COLUMNS = ("zone_id", "zone_type", "name", "area_ha", "geometry")
ZONAL_COLUMNS = ("zone_id", "class_id", "hectares", "masked_hectares")

# Two zones may share a pixel, but not the same part of it. Reprojecting moves
# shared edges apart by millimetres, so allow a sum slightly above 1.
MAX_OVERLAP = 0.01


class PixelWeights(NamedTuple):
    """The pixels one zone touches. Three 1-D arrays of the same length.

    ``weight`` is the fraction of the pixel's area inside the zone, 0 < w <= 1.
    Each (row, col) pair appears once.
    """

    row: np.ndarray
    col: np.ndarray
    weight: np.ndarray


def pixel_boxes(geobox: GeoBox, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The squares of the given pixels, as an array of polygons. Done for you."""
    t = geobox.affine
    if t.b or t.d:
        raise ValueError("only north-up rasters are supported")
    x, y = t.c + cols * t.a, t.f + rows * t.e
    return shapely.box(x, y + t.e, x + t.a, y)


# --------------------------------------------------------------------------
# YOU WRITE: 1. reading the zones
# --------------------------------------------------------------------------

def load_zones(
    path: str | Path, id_col: str, *, name_col: str | None = None, zone_type: str = "zone"
) -> gpd.GeoDataFrame:
    """Read a polygon layer and check it can be used as zones.

    Rules (the tests check each one)
    --------------------------------
    1. ``path`` does not exist -> ``FileNotFoundError`` naming it.
    2. No CRS in the file -> ``CRSMismatchError``.
    3. ``id_col`` or ``name_col`` not in the file -> ``ValueError`` naming it.
    4. ``id_col`` must hold text, else ``ValueError``. California GEOIDs start
       with "06": read as a number the zero is gone, and the id no longer
       joins to any census table.
    5. A missing or repeated id -> ``ValueError`` (naming a repeated one).
    6. A missing, empty or non-polygon geometry -> ``ValueError`` naming its id.
    7. An invalid polygon is repaired, with a WARNING naming its id.
    8. Result: exactly ``ZONE_COLUMNS``, index 0..n-1, file order, in the FILE'S
       CRS (the caller reprojects, once per fire). ``name`` is ``name_col``, or
       the id when that is None.
    9. ``area_ha``: the whole zone's area, measured in ``EQUAL_AREA_CRS``.

    Hints
    -----
    * GDAL reads a zipped shapefile directly: ``gpd.read_file("x.zip")``.
    * ``pd.api.types.is_string_dtype`` for rule 4. A missing id in a text
      column is ``None`` or NaN: ``isna()`` finds both.
    * You solved rule 7 in Phase 9: look at ``pipeline._polygonal``.
    * Why not measure rule 9 in EPSG:4326? What unit would ``.area`` have? And
      why not UTM? One zone can be in two fires with different UTM zones, but
      it has one row in ``dim_zone``.
    """
    path=Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise CRSMismatchError(f"No CRS found in file: {path}")
    
    if id_col not in gdf.columns:
        raise ValueError(f"ID column '{id_col}' not found in file: {path}")
    if name_col is not None and name_col not in gdf.columns:
        raise ValueError(f"Name column '{name_col}' not found in file: {path}")

    if not pd.api.types.is_string_dtype(gdf[id_col]):
        raise ValueError(f"ID column '{id_col}' must hold text in file: {path}")
    
    if gdf[id_col].isna().any():
        raise ValueError(f"ID column '{id_col}' contains missing values in file: {path}")
    if gdf[id_col].duplicated().any():
        dup_id = gdf[id_col][gdf[id_col].duplicated()].iloc[0]
        raise ValueError(f"ID column '{id_col}' contains duplicated value '{dup_id}' in file: {path}")
    
    ids = gdf[id_col]
    geom = gdf.geometry

    # Rule 6: every zone needs a real polygon, named by its id
    bad = geom.isna() | geom.is_empty | ~geom.geom_type.isin(["Polygon", "MultiPolygon"])
    if bad.any():
        first = bad.idxmax()
        kind = "missing" if geom[first] is None else (
            "empty" if geom[first].is_empty else geom[first].geom_type)
        raise ValueError(
            f"zone {ids[first]!r} in {path.name}: geometry is {kind}, expected a polygon"
            f" ({bad.sum()} bad zone(s) in all)"
        )

    # Rule 7: repair invalid polygons, never silently
    invalid = ~geom.is_valid
    if invalid.any():
        reasons = shapely.is_valid_reason(geom[invalid].values)
        for zone_id, reason in zip(ids[invalid], reasons):
            logger.warning("%s: zone %r is invalid (%s); repaired with make_valid",
                           path.name, zone_id, reason)
        geom = geom.copy()
        geom[invalid] = [_polygonal(g) for g in shapely.make_valid(geom[invalid].values)]

    # Rules 8-9: exactly ZONE_COLUMNS, file order, file CRS; area in an equal-area CRS
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ids.to_numpy(),
            "zone_type": zone_type,
            "name": (gdf[name_col] if name_col is not None else ids).to_numpy(),
            "area_ha": geom.to_crs(EQUAL_AREA_CRS).area.to_numpy() / 10_000,
        },
        geometry=geom.to_numpy(),
        crs=gdf.crs,
    )
    return zones[list(ZONE_COLUMNS)]



# --------------------------------------------------------------------------
# YOU WRITE: 2. how much of each pixel is inside one zone?
# --------------------------------------------------------------------------

def pixel_weights(geom, geobox: GeoBox, method: str = "exact") -> PixelWeights:
    """Which pixels of ``geobox`` does ``geom`` cover, and how much of each?

    ``geom`` is one Polygon or MultiPolygon, already in the raster's CRS (a raw
    shapely geometry can't tell you its CRS; ``zonal_class_areas`` checks).

    Intuition for "exact"
    ---------------------
    Computing polygon intersections for every pixel would be slow. But only
    pixels the zone's OUTLINE passes through can be partly inside. Every other
    pixel is completely in or completely out, and there the centre test is
    already exact. So: centre test everywhere, then correct the outline pixels.

    Rules
    -----
    * ``method`` not in ``METHODS`` -> ``ValueError`` naming it.
    * "centre": weight 1 where the pixel centre is inside, no other rows.
    * "exact": weight = area(pixel ∩ zone) / area(pixel).
    * Only pixels with weight > 0, each pixel once, also when two parts of a
      MultiPolygon share it.
    * Holes are outside. Parts of the zone off the raster are ignored. Nothing
      on the raster -> three empty arrays, no error.

    Check yourself: for a zone inside the raster,
    ``weight.sum() * pixel_area == geom.area``.

    Hints
    -----
    * ``rasterio.features.rasterize([geom], out_shape=..., transform=...)``
      is the centre test, as in ``perimeter_mask``.
    * Rasterize ``geom.boundary`` with ``all_touched=True`` for the outline
      pixels. (All-touched is wrong for areas, and right for finding candidates.)
    * ``shapely.intersection(boxes, geom)`` and ``shapely.area(...)`` take
      whole arrays: no Python loop over pixels.
    * An outline pixel can end up with weight 0. Drop those last.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    
    shape = geobox.shape
    transform = geobox.transform

    #centre test: all pixels whose centre is inside the geometry
    centre_mask = rasterio.features.rasterize(
        [geom],
        out_shape=shape,
        transform=transform,
        all_touched=False,
        dtype=float,
    )

    if method == "centre":
        row, col = np.nonzero(centre_mask)
        weight = np.ones_like(row, dtype=float)
        return PixelWeights(row=row, col=col, weight=weight)

    #"exact": compute the exact area overlap for each pixel
    weight_grid = centre_mask.astype(np.float64)

    #find candidate outline pixels: those whose centre is not inside but whose boundary intersects the pixel
    outline_mask = rasterio.features.rasterize(
        [(geom.boundary, 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    ).astype(bool)

    out_rows, out_cols = np.nonzero(outline_mask)

    if len(out_rows) >= 1:
        #build bounding boxes
        for r, c in zip(out_rows, out_cols):
            pixel_geom = shapely.box(
                *rasterio.transform.xy(transform, r, c, offset='ul'),
                *rasterio.transform.xy(transform, r, c, offset='lr')
            )
            intersection_area = shapely.area(shapely.intersection(pixel_geom, geom))
            if intersection_area > 0:
                weight_grid[r, c] = intersection_area / (transform.a * -transform.e)  # pixel area

    #keep pixels with non-zero weight
    row, col = np.nonzero(weight_grid)
    weight = weight_grid[row, col]
    return PixelWeights(row=row, col=col, weight=weight)

    


# --------------------------------------------------------------------------
# YOU WRITE: 3. hectares per zone and class
# --------------------------------------------------------------------------

def zonal_class_areas(
    classes: xr.DataArray,
    zones: gpd.GeoDataFrame,
    *,
    within: xr.DataArray | None = None,
    method: str = "exact",
    n_classes: int = len(EFFIS_THRESHOLDS) + 1,
) -> pd.DataFrame:
    """Hectares of each class in each zone, as ``ZONAL_COLUMNS``.

    Parameters
    ----------
    within : bool DataArray, optional
        Count only these pixels (the fire's ``perimeter_mask``). None = all.

    Rules
    -----
    * ``assert_crs(zones, <the raster's CRS>)`` before anything else. Never
      reproject here: a silent fix hides the caller's mistake.
    * ``classes`` not uint8 -> ``TypeError``. CRS not projected in metres ->
      ``ValueError``. ``within`` on another grid -> ``ValueError``.
    * Per zone, the same rows as ``fact_class_area``: one per class
      0..n_classes-1 (0.0 if it never occurs) with ``masked_hectares = 0.0``,
      then a ``NODATA_CLASS`` row with ``hectares = 0.0`` and the unmeasured
      area in ``masked_hectares``.
    * A zone with no counted area at all gets NO rows: 9,000 tracts were
      not in this fire, and saying so nine thousand times is noise.
    * Zones in input order, class rows in class order.
    * A counted pixel with any other class value -> ``ValueError``.
    * Overlapping zones -> ``ValueError``: if a counted pixel's weights add up
      to more than ``1 + MAX_OVERLAP``, its hectares are in the table twice.
    * Nothing passed in is modified.

    Hints
    -----
    * ``np.bincount(values, weights=w, minlength=256)`` sums weights per class.
    * For the overlap rule keep one float array the size of the raster and add
      each zone's weights to it. Why is ``total[row, col] += weight`` safe here,
      when repeated indices would normally lose additions?
    * Your ``class_areas`` already has the metre check, the pixel area and the
      check for unexpected values.
    """
    geobox = classes.odc.geobox
    assert_crs(zones, geobox.crs)  # first: never reproject here

    if classes.dtype != np.uint8:
        raise TypeError(f"classes must be uint8, got {classes.dtype}")

    crs = geobox.crs
    if crs is None or not crs.projected or crs.units != ("metre", "metre"):
        raise ValueError(f"classes CRS must be projected in metres, got {crs!r}")

    # within: same GRID, not just the same shape (a shifted grid has the same shape)
    if within is not None:
        if not isinstance(within, xr.DataArray):
            raise TypeError("within must be an xarray DataArray or None")
        if within.odc.geobox != geobox:
            raise ValueError("within must be on the same grid as classes")

    class_arr = classes.to_numpy()
    counted = (np.ones(class_arr.shape, dtype=bool) if within is None
               else within.to_numpy().astype(bool))
    aff = geobox.affine
    pixel_area_ha = abs(aff.a * aff.e - aff.b * aff.d) / 10_000.0
    valid_codes = np.zeros(256, dtype=bool)
    valid_codes[:n_classes] = True
    valid_codes[NODATA_CLASS] = True

    # Overlap check: add each zone's weights to one raster-sized array. Safe with
    # +=, because pixel_weights lists each pixel at most once per zone.
    total = np.zeros(class_arr.shape, dtype=float)
    rows = []
    for zone_id, geom in zip(zones["zone_id"], zones.geometry):
        pw = pixel_weights(geom, geobox, method=method)
        keep = counted[pw.row, pw.col]
        r, c, w = pw.row[keep], pw.col[keep], pw.weight[keep]
        if w.sum() == 0:
            continue  # not in this fire: no rows at all

        total[r, c] += w
        v = class_arr[r, c]
        unexpected = np.unique(v[~valid_codes[v]])
        if unexpected.size:
            raise ValueError(
                f"zone {zone_id!r}: unexpected class value(s) {unexpected.tolist()} "
                f"(expected 0..{n_classes - 1} or {NODATA_CLASS})"
            )

        ha = np.bincount(v, weights=w, minlength=256) * pixel_area_ha
        for class_id in range(n_classes):
            rows.append((zone_id, class_id, float(ha[class_id]), 0.0))
        rows.append((zone_id, NODATA_CLASS, 0.0, float(ha[NODATA_CLASS])))

    over = total > 1 + MAX_OVERLAP
    if over.any():
        r, c = np.argwhere(over)[0]
        raise ValueError(
            f"zones overlap: {int(over.sum())} counted pixel(s) covered more than once "
            f"(e.g. row {r}, col {c}, total weight {total[r, c]:.3f}); "
            "their hectares would be counted twice"
        )

    return pd.DataFrame(rows, columns=list(ZONAL_COLUMNS)).astype(
        {"zone_id": object, "class_id": "int64", "hectares": "float64", "masked_hectares": "float64"}
    )



# --------------------------------------------------------------------------
# YOU WRITE: 4. light polygons for a map
# --------------------------------------------------------------------------

def export_display_geometry(
    zones: gpd.GeoDataFrame, path: str | Path, *, tolerance_m: float = 20.0
) -> Path:
    """Simplify the zones and write them as GeoJSON in EPSG:4326.

    For drawing only. Never compute areas from this file.

    Intuition: neighbours share a border. Simplify each polygon on its own and
    the two copies of that border lose different vertices, so the map shows
    slivers and overlaps. The zones must be simplified TOGETHER, as one
    "coverage", so that each shared border is simplified once.

    Rules
    -----
    * No zones -> ``ValueError``. ``tolerance_m`` negative or not finite ->
      ``ValueError``. No CRS -> ``CRSMismatchError``.
    * Simplify in ``EQUAL_AREA_CRS``, where the tolerance is in metres. In
      EPSG:4326 a tolerance of 20 means 20 DEGREES.
    * Neighbours still share their borders afterwards: no gaps, no overlaps.
    * Then reproject to ``DISPLAY_CRS``.
    * One feature per ``zone_id``, in input order, all valid, with the
      properties ``zone_id`` and ``name`` only. (Numbers live in the tables;
      a copy here would go stale.)
    * Written through ``atomic_path``; an old file is replaced. Returns
      ``Path(path)``. ``zones`` is not modified.

    Hints
    -----
    * ``GeoSeries.simplify_coverage(tolerance)``, not ``.simplify``.
    * ``gdf.to_file(tmp, driver="GeoJSON")``: the temporary name ends in
      ".tmp", so GDAL can't guess the driver.
    """
    if zones.empty:
        raise ValueError("No zones provided")
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("Invalid tolerance_m")
    if zones.crs is None:
        raise CRSMismatchError("Zones have no CRS")

    zones = zones.to_crs(EQUAL_AREA_CRS)
    zones["geometry"] = zones.geometry.simplify_coverage(tolerance_m)
    zones = zones.to_crs(DISPLAY_CRS)
    zones = zones.loc[:, ["zone_id", "name", "geometry"]]
    path = Path(path)
    with atomic_path(path) as tmp:
        zones.to_file(tmp, driver="GeoJSON")
    return path
