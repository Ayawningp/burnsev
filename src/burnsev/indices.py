"""Phase 8: relative burn indices and the unburned offset.

dNBR measures ABSOLUTE change: sparse vegetation has little to lose, so it
can burn completely and still score low. The relative indices divide by how
much was there to begin with. All values here are in plain units, NOT x1000
(the same convention as ``severity.py``):

    offset dNBR = dNBR - mean(dNBR over unburned land near the fire)
    RdNBR       = dNBR / sqrt(|NBR_pre|)       Miller & Thode (2007)
    RBR         = dNBR / (NBR_pre + 1.001)     Parks et al. (2014)

What is done for you vs. what you write
---------------------------------------
* Done: ``MIN_ABS_PRE``.
* YOU WRITE: ``rdnbr``, ``rbr``, ``unburned_buffer``, ``unburned_offset``,
  ``offset_dnbr``.

``rdnbr``, ``rbr`` and ``offset_dnbr`` keep the grid, return float32 and never
return ``inf``. ``rdnbr`` and ``rbr`` stay lazy. ``unburned_offset`` computes.
"""
from __future__ import annotations

import geopandas as gpd  # noqa: F401  (you will need it)
import numpy as np  # noqa: F401  (you will need it)
import xarray as xr

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)

from burnsev.compare import reference_ring  # noqa: F401  (you will need it)
from burnsev.crs import assert_crs  # noqa: F401  (you will need it)

# Below this |NBR_pre|, RdNBR is a division by almost nothing. Parks et al.
# (2014) replace such values with 0.001. We return NaN instead: "can't tell"
# is more honest than a huge number that always lands in class "high".
MIN_ABS_PRE = 0.001


# --------------------------------------------------------------------------
# YOU WRITE: 1. the two relative indices
# --------------------------------------------------------------------------

def rdnbr(nbr_pre: xr.DataArray, d: xr.DataArray) -> xr.DataArray:
    """d / sqrt(|nbr_pre|).

    Rules
    -----
    * Different grids (``.odc.geobox``) -> ``ValueError``. Non-float dtype on
      either side -> ``TypeError``.
    * NaN in either input -> NaN.
    * ``|nbr_pre| < MIN_ABS_PRE`` -> NaN. Never ``inf``, and no
      ``RuntimeWarning`` when computed.
    * The sign of ``d`` survives (regrowth stays negative), also where
      ``nbr_pre`` is negative.
    * float32, lazy in -> lazy out, name ``"rdnbr"``.

    Hint: you solved the same zero-denominator problem in ``nbr``.
    """
    if not np.issubdtype(nbr_pre.dtype, np.floating) or not np.issubdtype(d.dtype, np.floating):
        raise TypeError("Inputs must be float")

    if nbr_pre.odc.geobox != d.odc.geobox:
        raise ValueError("Different grids")

    abs_nbr_pre = np.abs(nbr_pre)
    valid_deom = abs_nbr_pre >= MIN_ABS_PRE

    safe_deom = np.sqrt(abs_nbr_pre.where(valid_deom, 1.0))

    result = xr.where(valid_deom, d / safe_deom, np.nan)
    result = result.astype(np.float32)
    result.name = "rdnbr"
    return result


def rbr(nbr_pre: xr.DataArray, d: xr.DataArray) -> xr.DataArray:
    """d / (nbr_pre + 1.001).

    Rules
    -----
    * Same grid, dtype, NaN, float32 and lazy rules as ``rdnbr``; name
      ``"rbr"``.
    * ``nbr_pre == 0`` gives a finite value (that is the point of RBR).
    * ``nbr_pre + 1.001 <= 0`` -> NaN. NBR of real reflectance is in [-1, 1],
      but the Sentinel-2 offset can push dark pixels slightly negative, and
      then NBR leaves that range. A negative denominator would flip a burn
      into regrowth.
    """
    if not np.issubdtype(nbr_pre.dtype, np.floating) or not np.issubdtype(d.dtype, np.floating):
        raise TypeError("Inputs must be float")

    if nbr_pre.odc.geobox != d.odc.geobox:
        raise ValueError("Different grids")

    abs_nbr_pre = np.abs(nbr_pre)
    valid_den = nbr_pre + 1.001 > 0

    safe_den = (nbr_pre + 1.001).where(valid_den, 1.0)

    result = xr.where(valid_den, d / safe_den, np.nan)
    result = result.astype(np.float32)
    result.name = "rbr"
    return result


# --------------------------------------------------------------------------
# YOU WRITE: 2. where is "unburned"?
# --------------------------------------------------------------------------

def unburned_buffer(perimeter, inner_m: float, outer_m: float, *, exclude=None):
    """Unburned reference land: ``inner_m`` to ``outer_m`` outside the perimeter.

    Rules
    -----
    * Reuse ``compare.reference_ring``: it already handles metres-only CRSs,
      holes and several polygons. Do not write the ring geometry again.
    * Both distances are measured from the perimeter. ``reference_ring``
      takes a WIDTH and a gap, so ``outer_m`` is not its ``width_m``.
    * ``outer_m > inner_m >= 0``, else ``ValueError``.
    * ``exclude`` (optional GeoSeries/GeoDataFrame): land that must not count
      as reference, e.g. built-up blocks or another recent burn. It must be
      in the perimeter's CRS (``assert_crs``; reprojecting is the caller's
      job). Subtract it from the ring.
    * Nothing left after the subtraction -> ``ValueError``.
    * Return a GeoSeries with one geometry, in the perimeter's CRS. Inputs
      are not modified.
    """
    if outer_m <= inner_m or inner_m < 0:
        raise ValueError("Invalid distances")

    ring = reference_ring(perimeter, width_m=outer_m - inner_m, gap_m=inner_m) #reference_ring creates a GeoSeries

    if exclude is not None:
        assert_crs(exclude, perimeter.crs)
        ring = ring.difference(exclude.union_all())

    if ring.is_empty.any():
        raise ValueError("Nothing left after subtraction")

    return ring


def overlap_ha(land: gpd.GeoSeries, other: gpd.GeoSeries) -> float:
    """Hectares of ``land`` that ``other`` covers. Done for you (Phase 11).

    Both in the same projected CRS in metres. Overlapping polygons count once.
    """
    assert_crs(other, land.crs)
    unit = land.crs.axis_info[0].unit_name if land.crs.is_projected else "degree"
    if unit != "metre":
        raise ValueError(f"areas need a projected CRS in metres, got {land.crs}")
    return float(land.union_all().intersection(other.union_all()).area / 10_000)


# --------------------------------------------------------------------------
# YOU WRITE: 3. the offset
# --------------------------------------------------------------------------

def unburned_offset(d: xr.DataArray, unburned: xr.DataArray) -> float:
    """Mean dNBR over the unburned mask, as a plain Python float.

    Rules
    -----
    * ``unburned`` must be bool -> else ``TypeError``. Same grid as ``d`` ->
      else ``ValueError``.
    * NaN pixels are ignored. No True pixel, or no finite dNBR under the
      mask -> ``ValueError`` (cloud over the whole ring, or a ring that fell
      off the grid because the load area wasn't buffered).
    * Accumulate in float64.
    """
    if unburned.dtype != bool:
        raise TypeError("unburned must be bool")
    if d.odc.geobox != unburned.odc.geobox:
        raise ValueError("Different grids")

    masked = d.where(unburned)
    valid = masked.notnull()
    if not valid.any():
        raise ValueError("No valid pixels under the mask")

    return float(masked.astype(np.float64).mean())


def offset_dnbr(d: xr.DataArray, unburned: xr.DataArray) -> xr.DataArray:
    """``d`` minus ``unburned_offset(d, unburned)``.

    Rules: subtracted everywhere, inside and outside the mask; float32, same
    grid; name ``"offset_dnbr"``. NaN stays NaN.
    """
    offset = unburned_offset(d, unburned)

    result = d - offset
    result = result.astype(np.float32)
    result.name = "offset_dnbr"
    return result
