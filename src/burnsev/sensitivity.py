"""Phase 8: how much does the answer depend on choices we made?

Three choices, every combination: which index, which thresholds, which
post-fire scene.

    config --select_scenes / post_candidates--> pre, [post #1, post #2]
    per post scene:
        clean pair --> NBR_pre, dNBR --compute_indices--> 4 rasters (in memory)
        rasters --iter_classified--> 5 indices x 3 shifts --area_rows--> fact_sensitivity
                                            |
                 DINS points (optional) ----+--agreement_rows--> fact_sensitivity_agreement

Comparing indices fairly
------------------------
Each index needs thresholds on its own scale. If those also come from
different papers, a changed map could be the index OR the paper. So dNBR,
offset dNBR, RdNBR and RBR all use Table 3 of Parks et al. (2014): one set of
field plots, one method, 4 classes. ``dnbr_effis`` is your Phase 4 result
(5 classes), kept as an anchor: at shift 0 on the first scene it must equal
``class_areas.csv``. Comparing ``dnbr`` with ``dnbr_effis`` shows what the
choice of thresholds alone does.

Limits to state in the write-up: Parks fitted these on Landsat over 18
western US fires; you apply them to Sentinel-2, in chaparral, weeks after the
fire. That is one more reason to report a range and not one number.

What is done for you vs. what you write
---------------------------------------
* Done: ``IndexSpec``, ``INDEX_SPECS``, columns, ``iter_classified``,
  ``SweepResult``.
* YOU DECIDE: ``SHIFTS``.
* YOU WRITE: ``shift_thresholds``, ``compute_indices``, ``area_rows``,
  ``agreement_rows``, ``sensitivity_sweep`` (and ``stac.post_candidates``).
"""
from __future__ import annotations

import math
from typing import Iterator, Mapping, NamedTuple, Sequence

import dask  # noqa: F401  (you will need it)
import geopandas as gpd
import numpy as np  # noqa: F401  (you will need it)
import pandas as pd
import xarray as xr

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)

from burnsev import stac  # noqa: F401  (you will need it)
from burnsev.clean import clean_pair, read_scale_offset  # noqa: F401
from burnsev.compare import buffer_aoi  # noqa: F401
from burnsev.config import FireConfig
from burnsev.indices import (  # noqa: F401
    offset_dnbr,
    rbr,
    rdnbr,
    unburned_buffer,
    unburned_offset,
)
from burnsev.load import load_bands  # noqa: F401
from burnsev.pipeline import gather_items, read_perimeter  # noqa: F401
from burnsev.severity import (  # noqa: F401
    CLASS_NAMES,
    EFFIS_THRESHOLDS,
    NIR,
    NODATA_CLASS,
    SWIR2,
    class_areas,
    classify,
    dnbr,
    nbr,
    perimeter_mask,
)
from burnsev.validate import Crosswalk, validate_points  # noqa: F401


class IndexSpec(NamedTuple):
    """One index as the sweep classifies it.

    raster : key into ``compute_indices``' result.
    thresholds : plain units (published values / 1000).
    class_names : one more than thresholds.
    source : where the thresholds come from.
    """

    raster: str
    thresholds: tuple[float, ...]
    class_names: tuple[str, ...]
    source: str


PARKS_CLASSES = ("unchanged", "low", "moderate", "high")
_PARKS = "Parks et al. 2014, Table 3, all plots"

INDEX_SPECS: dict[str, IndexSpec] = {
    "dnbr_effis": IndexSpec("dnbr", EFFIS_THRESHOLDS, CLASS_NAMES, "EFFIS (Phase 4)"),
    "dnbr": IndexSpec("dnbr", (0.042, 0.180, 0.422), PARKS_CLASSES, _PARKS),
    "offset_dnbr": IndexSpec("offset_dnbr", (0.042, 0.180, 0.422), PARKS_CLASSES, _PARKS),
    "rdnbr": IndexSpec("rdnbr", (0.099, 0.319, 0.704), PARKS_CLASSES, _PARKS),
    "rbr": IndexSpec("rbr", (0.035, 0.130, 0.298), PARKS_CLASSES, _PARKS),
}

# --------------------------------------------------------------------------
# YOU DECIDE: how far is a "reasonable" threshold shift?
# --------------------------------------------------------------------------
# RELATIVE shifts: -0.2 means every threshold is 20 % lower. The issue asked
# for an absolute +/-0.05, but that breaks here: it turns the lowest dNBR
# (0.042) and RBR (0.035) thresholds negative, so unchanged land becomes
# "low", and 0.05 is a much bigger step for RBR than for RdNBR.
# Pick the size, and write your reason next to it BEFORE the live run.
SHIFTS: tuple[float, ...] = (-0.2, 0.0, 0.2) #keeps all thresholds non-negative and maintains relative scaling across indices(Parks table 3)

NOT_MEASURED = "not_measured"  # class_name of the NODATA_CLASS row, as in class_areas.csv

# One row per (index, shift, post_date, class), class 255 included.
FACT_SENSITIVITY_COLUMNS = (
    "fire_id",                # str
    "index",                  # str, a key of INDEX_SPECS
    "shift",                  # float64, relative threshold shift
    "post_date",              # str, "YYYY-MM-DD"
    "scene_rank",             # int64, 1 = the scene Phase 5 uses
    "class_id",               # int64, 255 = not measured
    "class_name",             # str
    "hectares",               # float64
    "fraction_of_perimeter",  # float64
)

# One row per (index, shift, post_date). Kept apart from the areas: an
# accuracy repeated on every class row invites summing or averaging it wrong.
FACT_AGREEMENT_COLUMNS = (
    "fire_id", "index", "shift", "post_date", "scene_rank",
    "overall",         # float64
    "n_measurable",    # int64
    "n_unmeasurable",  # int64
    "n_excluded",      # int64
)


class SweepResult(NamedTuple):
    """Output of ``sensitivity_sweep``.

    areas : DataFrame, ``FACT_SENSITIVITY_COLUMNS``
    agreement : DataFrame, ``FACT_AGREEMENT_COLUMNS``, or None without points
    offsets : dict post_date -> the dNBR offset subtracted for that scene
    """

    areas: pd.DataFrame
    agreement: pd.DataFrame | None
    offsets: dict[str, float]


# --------------------------------------------------------------------------
# YOU WRITE: 1. shifted thresholds
# --------------------------------------------------------------------------

def shift_thresholds(thresholds: Sequence[float], shift: float) -> tuple[float, ...]:
    """Every threshold times ``(1 + shift)``.

    Rules
    -----
    * ``shift`` must be finite and > -1, else ``ValueError``. (At -1 all
      thresholds are 0; below it their order reverses.)
    * ``shift == 0`` returns the thresholds unchanged, exactly.
    * Plain Python floats. ``classify`` validates the rest.
    """
    if not math.isfinite(shift) or shift <= -1:
        raise ValueError("shift must be finite and > -1")
    if shift == 0:
        return tuple(float(t) for t in thresholds)
    return tuple(float(t) * (1 + shift) for t in thresholds)


# --------------------------------------------------------------------------
# YOU WRITE: 2. all index rasters for one scene pair, in memory
# --------------------------------------------------------------------------

def compute_indices(
    nbr_pre: xr.DataArray, d: xr.DataArray, unburned: xr.DataArray
) -> dict[str, xr.DataArray]:
    """The four rasters ``INDEX_SPECS`` refers to: dnbr, offset_dnbr, rdnbr, rbr.

    Rules
    -----
    * Keys exactly ``{"dnbr", "offset_dnbr", "rdnbr", "rbr"}``.
    * ``rdnbr`` and ``rbr`` are built from the OFFSET dNBR, as in Parks et
      al. (2014), whose thresholds we use.
    * Results are NumPy-backed, and each source pixel is read ONCE.

    The trap: everything so far has been lazy, and ``class_areas`` computes.
    Fifteen classifications of a lazy dNBR means fifteen downloads of the
    same scene. ``d`` and ``nbr_pre`` also share the pre-fire bands, so
    computing them one after the other reads those twice.

    Hint: ``dask.compute(a, b)`` runs both graphs together and shares common
    steps. ``a.compute(); b.compute()`` does not.
    """
    # Read the sources once, in one graph: d and nbr_pre share the pre-fire
    # bands. Everything below then runs on NumPy, so nothing is re-read
    # (offset_dnbr's unburned_offset computes, which would otherwise trigger
    # a separate read of d).
    nbr_pre, d, unburned = dask.compute(nbr_pre, d, unburned)

    off = offset_dnbr(d, unburned)
    # Parks et al. (2014) build RdNBR and RBR from the OFFSET dNBR.
    return {
        "dnbr": d,
        "offset_dnbr": off,
        "rdnbr": rdnbr(nbr_pre, off),
        "rbr": rbr(nbr_pre, off),
    }


def iter_classified(
    rasters: Mapping[str, xr.DataArray],
    specs: Mapping[str, IndexSpec] = INDEX_SPECS,
    shifts: Sequence[float] = SHIFTS,
) -> Iterator[tuple[str, float, xr.DataArray]]:
    """Yield ``(index name, shift, classes)`` for every combination. Done for you."""
    for name, spec in specs.items():
        for shift in shifts:
            yield name, float(shift), classify(
                rasters[spec.raster], shift_thresholds(spec.thresholds, shift)
            )


# --------------------------------------------------------------------------
# YOU WRITE: 3. areas for one scene, tidy
# --------------------------------------------------------------------------

def area_rows(
    rasters: Mapping[str, xr.DataArray],
    perimeter: xr.DataArray,
    *,
    fire_id: str,
    post_date: str,
    scene_rank: int,
    specs: Mapping[str, IndexSpec] = INDEX_SPECS,
    shifts: Sequence[float] = SHIFTS,
) -> pd.DataFrame:
    """``class_areas`` for every (index, shift), as a long table.

    Rules
    -----
    * Columns exactly ``FACT_SENSITIVITY_COLUMNS``, with the dtypes noted
      there; index 0..n-1.
    * Row order: specs order, then shifts order, then class id, with the
      ``NODATA_CLASS`` row (``class_name = NOT_MEASURED``) last.
    * Classes that never occur keep a row with 0.0 hectares.
    * The class COUNT differs between specs (5 for EFFIS, 4 for Parks):
      ``class_areas`` needs the right ``n_classes`` each time.
    * Within one configuration, hectares sum to the perimeter area and
      fractions sum to 1.

    Think about: the second scene is cloudier, so all its class areas shrink
    even if nothing on the ground changed. Which denominator would you use to
    compare the two scenes? (The script prints that one.)
    """
    rows: list[dict] = []

    for name, shift, classes in iter_classified(rasters, specs, shifts):
        spec = specs[name]
        report = class_areas(classes, perimeter, n_classes=len(spec.class_names))
        # Severity classes in id order (zero-area classes included), then
        # the unmeasured NODATA_CLASS row last.
        per_class = [
            *((cid, spec.class_names[cid], report.hectares[cid]) for cid in range(len(spec.class_names))),
            (int(NODATA_CLASS), NOT_MEASURED, report.masked_ha),
        ]
        for class_id, class_name, ha in per_class:
            rows.append({
                "fire_id": fire_id,
                "index": name,
                "shift": shift,
                "post_date": post_date,
                "scene_rank": scene_rank,
                "class_id": class_id,
                "class_name": class_name,
                "hectares": ha,
                "fraction_of_perimeter": ha / report.perimeter_ha,
            })

    out = pd.DataFrame(rows, columns=list(FACT_SENSITIVITY_COLUMNS))
    return out.astype({
        "fire_id": str, "index": str, "shift": "float64", "post_date": str,
        "scene_rank": "int64", "class_id": "int64", "class_name": str,
        "hectares": "float64", "fraction_of_perimeter": "float64",
    })


# --------------------------------------------------------------------------
# YOU WRITE: 4. agreement with DINS for one scene
# --------------------------------------------------------------------------

def agreement_rows(
    rasters: Mapping[str, xr.DataArray],
    points: gpd.GeoDataFrame,
    crosswalks: Mapping[int, Crosswalk],
    *,
    label_col: str,
    fire_id: str,
    post_date: str,
    scene_rank: int,
    specs: Mapping[str, IndexSpec] = INDEX_SPECS,
    shifts: Sequence[float] = SHIFTS,
) -> pd.DataFrame:
    """Phase 7's overall agreement for every (index, shift).

    Rules
    -----
    * ``crosswalks`` maps a class COUNT to its crosswalk (``{5: effis, 4:
      parks}``): class 3 means "moderate_high" in one and "high" in the
      other. A count that a spec needs and that is missing -> ``ValueError``
      naming the index, raised before anything is classified.
    * Use ``validate_points``' ``"all"`` report.
    * Columns exactly ``FACT_AGREEMENT_COLUMNS``; same row order as
      ``area_rows``; index 0..n-1.
    """
    # Check every spec has a crosswalk for its class count BEFORE classifying.
    for name, spec in specs.items():
        n_classes = len(spec.class_names)
        if n_classes not in crosswalks:
            raise ValueError(
                f"index {name!r} needs a crosswalk for {n_classes} classes; "
                f"got crosswalks for {sorted(crosswalks)}"
            )

    rows: list[dict] = []
    for name, shift, classes in iter_classified(rasters, specs, shifts):
        crosswalk = crosswalks[len(specs[name].class_names)]
        report = validate_points(points, classes, crosswalk, label_col=label_col)["all"]
        rows.append({
            "fire_id": fire_id,
            "index": name,
            "shift": shift,
            "post_date": post_date,
            "scene_rank": scene_rank,
            "overall": report.overall,
            "n_measurable": report.n_measurable,
            "n_unmeasurable": report.n_unmeasurable,
            "n_excluded": report.n_excluded,
        })

    out = pd.DataFrame(rows, columns=list(FACT_AGREEMENT_COLUMNS))
    return out.astype({
        "fire_id": str, "index": str, "shift": "float64", "post_date": str,
        "scene_rank": "int64", "overall": "float64",
        "n_measurable": "int64", "n_unmeasurable": "int64", "n_excluded": "int64",
    })


# --------------------------------------------------------------------------
# YOU WRITE: 5. the whole sweep
# --------------------------------------------------------------------------

def sensitivity_sweep(
    config: FireConfig,
    *,
    inner_m: float = 200.0,
    outer_m: float = 2200.0,
    exclude: gpd.GeoDataFrame | gpd.GeoSeries | None = None,
    n_scenes: int = 2,
    points: gpd.GeoDataFrame | None = None,
    crosswalks: Mapping[int, Crosswalk] | None = None,
    label_col: str = "DAMAGE",
    specs: Mapping[str, IndexSpec] = INDEX_SPECS,
    shifts: Sequence[float] = SHIFTS,
) -> SweepResult:
    """Run every (index, shift, post scene) for one fire.

    Steps
    -----
    1. ``points`` without ``crosswalks`` -> ``ValueError``, before any I/O.
    2. ``read_perimeter``, ``gather_items``.
    3. ``stac.select_scenes`` for the pre scene and ``stac.post_candidates``
       for ``n_scenes`` post scenes, both with the UNBUFFERED perimeter AOI,
       so rank 1 is the scene ``pipeline.run`` picks.
    4. Load area = ``buffer_aoi`` by more than ``outer_m`` (a few pixels of
       margin). Without it the ring is off the grid.
    5. ``unburned_buffer`` in ``config.crs``. ``exclude`` may arrive in any
       CRS: this is the caller, so reproject it here.
    6. For each post scene, ranked from 1: ``load_bands`` (exactly 2 time
       steps, else ``RuntimeError``), ``clean_pair``, ``nbr`` of the pre
       date, ``dnbr``, the two masks, ``compute_indices``, ``area_rows``
       and, with points, ``agreement_rows``.
    7. Concatenate the scenes with a fresh 0..n-1 index.

    Rules
    -----
    * Each scene gets its OWN offset: the unburned drift between Dec 18 and
      Feb 1 is not the drift between Dec 18 and Feb 21.
    * Writes nothing to disk. The script does that.

    Hint: ``stac.acquisition_date(items[0]).isoformat()`` gives ``post_date``.
    """
    # 1. Input checks, before any I/O.
    if points is not None:
        if crosswalks is None:
            raise ValueError("`points` provided without `crosswalks`")
        missing = {
            name: len(spec.class_names)
            for name, spec in specs.items()
            if len(spec.class_names) not in crosswalks
        }
        if missing:
            raise ValueError(f"no crosswalk for the class counts of {missing}")

    # 2. Perimeter and candidate items, exactly as pipeline.run does.
    aoi, perimeter = read_perimeter(config.perimeter, config.crs)
    items = gather_items(config, aoi)

    # 3. Scenes chosen on the UNBUFFERED AOI, so rank 1 is pipeline.run's post.
    pre_items, _ = stac.select_scenes(
        items, aoi, config.fire_start, config.fire_end, max_cloud=config.max_cloud
    )
    post_scenes = stac.post_candidates(
        items, aoi, config.fire_start, config.fire_end,
        n=n_scenes, max_cloud=config.max_cloud,
    )

    # 4. Load area: past the outer edge of the ring, plus a few pixels.
    load_aoi = buffer_aoi(aoi, outer_m + 3 * config.resolution, crs=config.crs)

    # 5. Unburned reference ring in the output CRS; exclude may be in any CRS.
    if exclude is not None:
        exclude = exclude.to_crs(config.crs)
    ring = unburned_buffer(perimeter, inner_m, outer_m, exclude=exclude)

    scale_offset = {
        NIR: read_scale_offset(pre_items[0], NIR),
        SWIR2: read_scale_offset(pre_items[0], SWIR2),
    }

    # 6. One pass per post scene, each with its own offset.
    area_frames: list[pd.DataFrame] = []
    agreement_frames: list[pd.DataFrame] = []
    offsets: dict[str, float] = {}

    for scene_rank, post_items in enumerate(post_scenes, start=1):
        post_date = stac.acquisition_date(post_items[0]).isoformat()

        ds = load_bands(
            pre_items + post_items, load_aoi, crs=config.crs, resolution=config.resolution
        )
        if "time" not in ds.dims or ds.sizes["time"] != 2:
            raise RuntimeError(
                f"Expected 2 time steps for post date {post_date}, "
                f"got {ds.sizes.get('time', 0)}"
            )

        clean = clean_pair(ds.isel(time=0), ds.isel(time=1), scale_offset, keep=config.keep)
        nbr_pre = nbr(clean.pre[NIR], clean.pre[SWIR2])
        d = dnbr(clean.pre, clean.post)

        perim_mask = perimeter_mask(perimeter, d)
        unburned_mask = perimeter_mask(ring, d)

        rasters = compute_indices(nbr_pre, d, unburned_mask)
        # rasters are NumPy now: this re-uses them and reads nothing.
        offsets[post_date] = unburned_offset(rasters["dnbr"], unburned_mask)

        common = dict(fire_id=config.name, post_date=post_date, scene_rank=scene_rank,
                      specs=specs, shifts=shifts)
        area_frames.append(area_rows(rasters, perim_mask, **common))
        if points is not None:
            agreement_frames.append(
                agreement_rows(rasters, points, crosswalks, label_col=label_col, **common)
            )

    # 7. Stack the scenes with a fresh 0..n-1 index.
    areas = pd.concat(area_frames, ignore_index=True)
    agreement = pd.concat(agreement_frames, ignore_index=True) if points is not None else None
    return SweepResult(areas=areas, agreement=agreement, offsets=offsets)

