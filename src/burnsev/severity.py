"""Phase 4: measuring burn severity.

Turn Phase 3's clean reflectance (``CleanPair``) into NBR, dNBR, severity
classes, a raster mask of the fire perimeter, and an area table that also
says how much of the perimeter could not be measured.

Pipeline:
    CleanPair.pre/post -> nbr -> dnbr -> classify --+
    perimeter (vector) -> perimeter_mask -----------+-> class_areas

What is done for you vs. what you write
---------------------------------------
* Done: constants, ``AreaReport``.
* YOU WRITE: ``nbr``, ``dnbr``, ``classify``, ``perimeter_mask``,
  ``class_areas``.

``nbr``, ``dnbr`` and ``classify`` stay lazy: Dask in, Dask out.
``perimeter_mask`` may return a NumPy-backed mask (one band of bools is small).
``class_areas`` is allowed to compute, like ``valid_fraction`` in Phase 3.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
import xarray as xr
import rasterio.features

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)

from burnsev.crs import assert_crs  # noqa: F401  (you will need it)

# Key & Benson (2006) breakpoints as used by EFFIS, in plain dNBR units
# (the roadmap table's "dNBR x 1000" values divided by 1000).
EFFIS_THRESHOLDS = (0.100, 0.270, 0.440, 0.660)
CLASS_NAMES = (
    "unburned_or_regrowth",  # 0: dNBR < 0.100
    "low",                   # 1: 0.100 <= dNBR < 0.270
    "moderate_low",          # 2: 0.270 <= dNBR < 0.440
    "moderate_high",         # 3: 0.440 <= dNBR < 0.660
    "high",                  # 4: dNBR >= 0.660
)
NODATA_CLASS = 255  # uint8 fill for "not measurable" (NaN dNBR)
NIR, SWIR2 = "nir08", "swir22"  # B8A and B12, the 20 m baseline


class AreaReport(NamedTuple):
    """Output of ``class_areas``. All numbers are plain Python floats.

    hectares : dict int -> float
        Area of each severity class inside the perimeter, one key for every
        class 0..n_classes-1 (zero if a class never occurs).
    masked_ha : float
        Area inside the perimeter with no measurement (``NODATA_CLASS``).
    perimeter_ha : float
        Rasterized perimeter area = sum(hectares.values()) + masked_ha.
    masked_fraction : float
        masked_ha / perimeter_ha.
    """

    hectares: dict[int, float]
    masked_ha: float
    perimeter_ha: float
    masked_fraction: float


# --------------------------------------------------------------------------
# YOU WRITE: 1. Normalized Burn Ratio
# --------------------------------------------------------------------------

def nbr(nir: xr.DataArray, swir2: xr.DataArray) -> xr.DataArray:
    """(nir - swir2) / (nir + swir2) for one date.

    Rules
    -----
    * Both inputs must have a float dtype, else ``TypeError``. Integer input
      means raw DNs: with a non-zero offset, NBR of DNs is NOT the NBR of
      reflectance.
    * Both inputs must be on the same grid (``.odc.geobox``), else
      ``ValueError``.
    * NaN in either input -> NaN.
    * ``nir + swir2 == 0`` -> NaN. No ``inf``, and no ``RuntimeWarning``
      when the result is computed.
    * Output float32, same grid as the inputs. Lazy in, lazy out.
    """
    if not (
        np.issubdtype(nir.dtype, np.floating) and
        np.issubdtype(swir2.dtype, np.floating)
    ):
        raise TypeError(
          f"Inputs must have a float dtype, got {nir.dtype} and {swir2.dtype}."
        )

    if nir.odc.geobox != swir2.odc.geobox:
        raise ValueError("Inputs must have the same .odc.geobox grid.")

    #convert to float 32
    nir_flt32 = nir.astype(np.float32)
    swir2_flt32 = swir2.astype(np.float32)

    denom = nir_flt32 + swir2_flt32
    #Masking
    safe_denom = denom.where(denom != 0)

    out = (nir_flt32 - swir2_flt32) / safe_denom
    out.name = "nbr"
    return out




# --------------------------------------------------------------------------
# YOU WRITE: 2. differenced NBR
# --------------------------------------------------------------------------

def dnbr(
    pre: xr.Dataset, post: xr.Dataset, *, nir: str = NIR, swir2: str = SWIR2
) -> xr.DataArray:
    """NBR_pre - NBR_post from Phase 3's ``CleanPair.pre`` / ``.post``.

    Rules
    -----
    * ``nir`` or ``swir2`` missing from either Dataset -> ``ValueError``
      naming the band.
    * ``pre`` and ``post`` on different grids -> ``ValueError``. Do not
      realign here.
    * Positive = vegetation loss. NaN wherever either date is NaN.
    * Output float32, 2-D (y, x), same grid. Lazy in, lazy out.
    """
    for label, ds in (("pre", pre), ("post", post)):
        for band in (nir, swir2):
            if band not in ds.data_vars:
                raise ValueError(
                    f"Missing required band {band!r} in {label} Dataset."
                )

    if pre.odc.geobox != post.odc.geobox:
        raise ValueError("Pre and Post dataset must have same odc.geobox")

    nbr_pre = nbr(pre[nir], pre[swir2])
    nbr_post = nbr(post[nir], post[swir2])

    out = (nbr_pre - nbr_post).astype(np.float32)

    if out.dims != ("y", "x"):
        raise ValueError(
            f"Expected 2-D ('y', 'x') output, got dims {out.dims}."
        )
    out.name = "dnbr" 
    return out
    


# --------------------------------------------------------------------------
# YOU WRITE: 3. severity classes
# --------------------------------------------------------------------------

def classify(
    dnbr: xr.DataArray, thresholds: Sequence[float] = EFFIS_THRESHOLDS
) -> xr.DataArray:
    """Bin dNBR into classes 0..len(thresholds).

    Rules
    -----
    * ``thresholds``: non-empty, all finite, strictly increasing, and at
      most 254 of them (classes must fit below ``NODATA_CLASS``); else
      ``ValueError``.
    * ``dnbr`` must have a float dtype, else ``TypeError``.
    * Left-closed bins: class k = number of thresholds <= value. So with
      EFFIS thresholds 0.099 -> 0, 0.100 -> 1, 0.270 -> 2, 0.660 -> 4.
    * Compare in ``dnbr``'s own dtype: a float32 dNBR of 0.44 is class 3,
      even if ``thresholds`` arrives as a float64 array.
    * NaN -> ``NODATA_CLASS``.
    * Output uint8, same grid. Lazy in, lazy out.
    """
    if not np.issubdtype(dnbr.dtype, np.floating):
      raise TypeError(f"dnbr must have a float dtype, got {dnbr.dtype}.")

    #Validate in flt64 to check for finiteness to prevent data overflow
    thresh_f64 = np.asarray(thresholds, dtype=np.float64)
    if thresh_f64.ndim != 1 or not (1 <= thresh_f64.size <= 254):
      raise ValueError("thresholds must be a 1-D sequence of 1 to 254 values.")
    if not (np.all(np.isfinite(thresh_f64)) and np.all(np.diff(thresh_f64) > 0)):
      raise ValueError("thresholds must be finite and strictly increasing.")

    #Trap 1:(dtype)
    thresh_typed = np.asarray(thresholds, dtype=dnbr.dtype) 
    if not (np.all(np.isfinite(thresh_typed)) and np.all(np.diff(thresh_typed) > 0)):
      raise ValueError(
        f"thresholds overflow or collide when cast to {dnbr.dtype}."
      )

    # Count thresholds <= dnbr; NaN pixels evaluate to 0 across comparisons.
    classes = xr.zeros_like(dnbr, dtype=np.uint8)
    for t in thresh_typed:
        classes = classes + (dnbr >= t).astype(np.uint8)

    #Trap 2:(NaN) Prevent Nan Pixels coming out as 0
    out = classes.where(dnbr.notnull(), NODATA_CLASS).astype("uint8")
    # Trap 3: attrs ride along through arithmetic, so the raw bands' "nodata = 0"
    # would reach the classes, where 0 means "unburned". Replace it (on a copy:
    # assign_attrs never touches dnbr's attrs).
    out = out.assign_attrs(nodata=NODATA_CLASS)
    out.name = "burn_severity"
    return out


# --------------------------------------------------------------------------
# YOU WRITE: 4. vector perimeter -> raster mask
# --------------------------------------------------------------------------

def perimeter_mask(perimeter, like) -> xr.DataArray:
    """Rasterize the fire perimeter onto ``like``'s exact grid.

    Parameters
    ----------
    perimeter : geopandas.GeoDataFrame or GeoSeries
        One or more polygons (holes = unburned islands, excluded).
    like : xr.DataArray or xr.Dataset
        Anything with a 2-D ``.odc.geobox``; the mask copies its grid.

    Rules
    -----
    * Empty ``perimeter`` -> ``ValueError``.
    * ``perimeter`` must already be in ``like``'s CRS (``assert_crs``, which
      raises ``CRSMismatchError``). Reprojecting is the caller's job.
    * Use ``like``'s exact shape and transform, not just its CRS.
    * Pixel-centre rule: a pixel is inside if its centre is inside
      (``all_touched=False``).
    * Returns bool, dims (y, x), ``.odc.geobox == like.odc.geobox``.
    """
    if len(perimeter) == 0 or perimeter.geometry.isna().all() or perimeter.geometry.is_empty.all():
        raise ValueError("perimeter must contain at least one non-empty geometry.")

    gbox = like.odc.geobox
    if len(gbox.shape) != 2:
        raise ValueError(f"Expected a 2-D GeoBox for 'like', got shape {gbox.shape}.")

    assert_crs(perimeter, gbox.crs)

    geoms = [
        geom
        for geom in perimeter.geometry
        if geom is not None and not geom.is_empty
    ]
    if not geoms:
        raise ValueError("perimeter contains no valid non-empty geometries.")

    arr = rasterio.features.rasterize(
        geoms,
        out_shape=gbox.shape,
        transform=gbox.affine,
        fill=0,
        default_value=1,
        all_touched=False,
        dtype=np.uint8,
    ).astype(bool)

    mask = odc.geo.xr.wrap_xr(arr, gbox)
    mask.name = "perimeter_mask"
    return mask

# --------------------------------------------------------------------------
# YOU WRITE: 5. area per class
# --------------------------------------------------------------------------

def class_areas(
    classes: xr.DataArray,
    perimeter: xr.DataArray,
    *,
    n_classes: int = len(EFFIS_THRESHOLDS) + 1,
) -> AreaReport:
    """Hectares per class inside the perimeter, plus the unmeasured part.

    The pixel size comes from ``classes``' own geobox, so it cannot disagree
    with the data. This one is allowed to compute.

    Rules
    -----
    * ``classes`` must be uint8, else ``TypeError``.
    * ``classes`` and ``perimeter`` on different grids -> ``ValueError``.
    * CRS must be projected with metre units, else ``ValueError``.
    * ``perimeter`` with no True pixel -> ``ValueError``.
    * Inside the perimeter, every value must be in 0..n_classes-1 or
      ``NODATA_CLASS``, else ``ValueError``.
    * Pixel area = |a*e - b*d| from the affine transform (m^2); 1 ha = 10^4 m^2.
    * Pixels outside the perimeter are ignored entirely.
    * Return an ``AreaReport`` with plain Python ints as keys and floats as
      values.
    """
    if classes.dtype != np.uint8:
        raise TypeError(f"classes must have dtype uint8, got {classes.dtype}.")
    if perimeter.dtype != bool:
        raise TypeError(f"perimeter must have dtype bool, got {perimeter.dtype}.")
    if not (1 <= n_classes <= 255):
        raise ValueError(
            f"n_classes must be between 1 and 255, got {n_classes}."
        )

    gbox = classes.odc.geobox
    if gbox != perimeter.odc.geobox:
        raise ValueError("classes and perimeter must share the same .odc.geobox grid.")

    crs = gbox.crs
    if crs is None or not crs.projected or crs.units != ("metre", "metre"):
        raise ValueError(
            f"CRS must be projected with metre units, got {crs!r}."
        )

    mask_vals = np.asarray(perimeter.values, dtype=bool)
    if not np.any(mask_vals):
        raise ValueError("perimeter contains no True pixels.")

    inside_vals = np.asarray(classes.values)[mask_vals]
    counts = np.bincount(inside_vals, minlength=256)

    # Validate that every pixel inside the perimeter is in 0..n_classes-1 or NODATA_CLASS
    valid_codes = set(range(n_classes)) | {int(NODATA_CLASS)}
    for code in np.flatnonzero(counts):
        if int(code) not in valid_codes:
            raise ValueError(
                f"Unexpected class value {int(code)} inside perimeter "
                f"(expected 0..{n_classes - 1} or {NODATA_CLASS})."
            )

    # Pixel area from affine determinant: |a*e - b*d| in m^2, converted to ha
    aff = gbox.affine
    pixel_area_ha = abs(aff.a * aff.e - aff.b * aff.d) / 10_000.0

    areas_by_class = {
        int(k): float(counts[k] * pixel_area_ha)
        for k in range(n_classes)
    }
    nodata_ha = float(counts[NODATA_CLASS] * pixel_area_ha)
    perimeter_ha = float(mask_vals.sum() * pixel_area_ha)


    return AreaReport(
        hectares=areas_by_class,
        masked_ha=nodata_ha,
        perimeter_ha=perimeter_ha,
        masked_fraction=nodata_ha / perimeter_ha
    )
