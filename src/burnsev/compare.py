"""Phase 4 diagnostic: dNBR inside the fire perimeter vs. a ring outside it.

If the pipeline works, the two distributions look clearly different: inside
shifted to high dNBR, outside centred near zero. If they overlap, something
upstream is wrong (scene timing, masking, scaling, the perimeter itself).

Workflow (the plotting lives in scripts/, not here):
    aoi_4326 --buffer_aoi--> load_bands --> clean_pair --> dnbr
    perimeter_utm --reference_ring--> ring_utm
    perimeter_mask(perimeter_utm), perimeter_mask(ring_utm) --dnbr_samples--> Samples

Why the buffer: ``load_bands`` clips to the AOI's bounding box, so without
it the "outside" is only the box corners the perimeter doesn't fill.

What is done for you vs. what you write
---------------------------------------
* Done: ``Samples``.
* YOU WRITE: ``buffer_aoi``, ``reference_ring``, ``dnbr_samples``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import xarray as xr

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)

from burnsev.crs import assert_crs  # noqa: F401  (you will need it)
from burnsev.load import TARGET_CRS

from pyproj import CRS
import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon


class Samples(NamedTuple):
    """Output of ``dnbr_samples``.

    inside, outside : np.ndarray
        1-D, finite dNBR values only, in row-major pixel order, same dtype
        as the dNBR input.
    inside_valid_fraction, outside_valid_fraction : float
        Finite pixels / mask pixels for each side. A low outside fraction
        (cloud over the ring) means the outside histogram is thin.
    """

    inside: np.ndarray
    outside: np.ndarray
    inside_valid_fraction: float
    outside_valid_fraction: float


# --------------------------------------------------------------------------
# YOU WRITE: 1. grow the load area, in metres
# --------------------------------------------------------------------------

def buffer_aoi(aoi, distance_m: float, *, crs: str = TARGET_CRS):
    """Buffer an EPSG:4326 AOI by ``distance_m`` metres; return it in EPSG:4326.

    Rules
    -----
    * ``aoi`` must be EPSG:4326 (``assert_crs``), the same AOI Phase 1 and
      ``load_bands`` take.
    * ``crs`` must be projected, else ``ValueError``: buffering in degrees
      is the trap this function exists to avoid.
    * ``distance_m`` must be > 0, else ``ValueError``.
    * Reproject to ``crs``, buffer, reproject back. Return a GeoSeries in
      EPSG:4326. ``aoi`` itself is not modified.
    """

    #Assert CRS
    assert_crs(aoi, "EPSG:4326")

    if distance_m <= 0:
        raise ValueError(f"distance_m must be > 0, got {distance_m}")
    target_crs = CRS.from_user_input(crs)
    if not target_crs.is_projected:
        raise ValueError(
            f"Target crs must be projected (in metres), got geographic CRS: {target_crs.name}"
        )

    #Extract geometry as a GeoSeries so we always return a GeoSeries
    #    and never mutate the input GeoDataFrame/GeoSeries
    geom_series = aoi.geometry if isinstance(aoi, gpd.GeoDataFrame) else aoi

    #Reproject -> Buffer -> Reproject back
    return geom_series.to_crs(target_crs).buffer(distance_m).to_crs("EPSG:4326")


# --------------------------------------------------------------------------
# YOU WRITE: 2. the comparison ring
# --------------------------------------------------------------------------

def reference_ring(perimeter, width_m: float, *, gap_m: float = 0.0):
    """Vector ring of unburned reference land around the perimeter.

    The ring is everything between ``gap_m`` and ``gap_m + width_m`` from the
    perimeter's OUTER boundary.

    Rules
    -----
    * ``perimeter``: GeoSeries or GeoDataFrame in a projected CRS with metre
      units, else ``ValueError``. Empty -> ``ValueError``.
    * ``width_m`` > 0 and ``gap_m`` >= 0, else ``ValueError``.
    * Holes in the perimeter (unburned islands) are part of the fire area,
      not the reference: the ring never overlaps them.
    * With several polygons, the ring never overlaps ANY of them (two fires
      50 m apart: neither one's ring lands on the other).
    * Return a GeoSeries with one geometry, in the perimeter's CRS.
    """
    #Validate numeric parameters
    if width_m <= 0:
        raise ValueError(f"width_m must be > 0, got {width_m}")
    if gap_m < 0:
        raise ValueError(f"gap_m must be >= 0, got {gap_m}")

    #Validate perimeter type, emptiness, and CRS (projected + metres)
    if not isinstance(perimeter, (gpd.GeoSeries, gpd.GeoDataFrame)):
        raise ValueError(f"perimeter must be a GeoSeries or GeoDataFrame, got {type(perimeter)}")

    geom_series = perimeter.geometry if isinstance(perimeter, gpd.GeoDataFrame) else perimeter
    if geom_series.empty or geom_series.is_empty.all():
        raise ValueError("perimeter cannot be empty")

    crs = geom_series.crs
    if crs is None or not crs.is_projected:
        raise ValueError(f"perimeter must have a projected CRS, got {crs}")

    unit_name = crs.axis_info[0].unit_name.lower() if crs.axis_info else ""
    if unit_name not in ("metre", "meter", "metres", "meters"):
        raise ValueError(f"perimeter CRS must use metre units, got '{unit_name}'")

    #Merge all geometries and fill interior holes (unburned islands)
    merged = geom_series.union_all()
    if merged.is_empty:
        raise ValueError("perimeter geometry union is empty")

    if isinstance(merged, Polygon):
        filled = Polygon(merged.exterior)
    elif isinstance(merged, MultiPolygon):
        filled = MultiPolygon([Polygon(p.exterior) for p in merged.geoms])
    else:
        raise ValueError(f"Expected Polygon or MultiPolygon after union, got {merged.geom_type}")

    #Build the ring around the outer boundary, then ensure it never overlaps
    #any part of the perimeter (handles nearby disjoint polygons when gap_m > 0)
    outer = filled.buffer(gap_m + width_m)
    inner = filled.buffer(gap_m) if gap_m > 0 else filled
    ring = outer.difference(inner).difference(filled)

    return gpd.GeoSeries([ring], crs=crs)



# --------------------------------------------------------------------------
# YOU WRITE: 3. pull out the values to plot
# --------------------------------------------------------------------------

def dnbr_samples(
    dnbr: xr.DataArray, inside: xr.DataArray, outside: xr.DataArray
) -> Samples:
    """Finite dNBR values under each mask. Allowed to compute.

    Rules
    -----
    * ``inside`` and ``outside`` must be bool, else ``TypeError``.
    * All three on the same grid (``.odc.geobox``), else ``ValueError``.
    * The masks must not overlap, else ``ValueError``: a pixel can't be both
      burned area and reference.
    * A mask with no True pixel, or with no finite dNBR under it ->
      ``ValueError`` naming the side ("inside" / "outside"). A histogram of
      nothing is a bug, not a result.
    * NaN pixels are dropped from the arrays but counted in the fractions.
    """
    #Validate mask dtypes
    if inside.dtype != bool or outside.dtype != bool:
        raise TypeError(
            f"inside and outside masks must have bool dtype, got {inside.dtype} and {outside.dtype}"
        )

    #Validate matching spatial grids
    geobox = dnbr.odc.geobox
    if inside.odc.geobox != geobox or outside.odc.geobox != geobox:
        raise ValueError("dnbr, inside, and outside must share the exact same .odc.geobox")

    #Extract raw NumPy arrays once (triggers Dask compute if lazy)
    d = np.asarray(dnbr.values)
    in_mask = np.asarray(inside.values)
    out_mask = np.asarray(outside.values)

    #Ensure masks do not overlap
    if np.any(in_mask & out_mask):
        raise ValueError("inside and outside masks must not overlap")

    #Extract samples and compute valid fractions for each side
    def _extract_side(mask: np.ndarray, side: str) -> tuple[np.ndarray, float]:
        total_pixels = int(mask.sum())
        if total_pixels == 0:
            raise ValueError(f"Mask '{side}' has no True pixels")

        masked_vals = d[mask]
        finite_mask = np.isfinite(masked_vals)
        finite_vals = masked_vals[finite_mask]

        if finite_vals.size == 0:
            raise ValueError(f"Mask '{side}' has no finite dNBR pixels")

        valid_frac = float(finite_vals.size / total_pixels)
        return finite_vals, valid_frac

    in_vals, in_frac = _extract_side(in_mask, "inside")
    out_vals, out_frac = _extract_side(out_mask, "outside")

    return Samples(
        inside=in_vals,
        outside=out_vals,
        inside_valid_fraction=in_frac,
        outside_valid_fraction=out_frac,
    )
