"""Phase 11: does the scar fade? NBR month by month after the fire.

    search_series --items--> load_series --raw DNs--> series_nbr --NBR per date--+
                                                                                 |
             monthly_composite  <------------------------------------------------+
                    |  one median image per month, nothing read yet
                    v
    compute_months: for each month: read it, recovery_by_class, save a part file
                    |
                    v
             fact_recovery.parquet

Intuition. Phase 4 compared two photos. This is a time-lapse. Healthy plants
push NBR up and the fire knocked it down, so "recovery" is how much of the
fall has been climbed back:

    R(t) = (NBR(t) - NBR_post) / (NBR_pre - NBR_post)      0 = as burned, 1 = as before

The trap in that formula: hills green up every spring, burned or not. If NBR
rises 0.1 on land that never burned, 0.1 of the rise on burned land is the
season too. So we also track CONTROL pixels, the unburned ring from Phase 8,
and subtract their change. That gives ``recovery_adjusted``.

Five decisions that differ from the issue text, and why
-------------------------------------------------------
* The adjusted column is new. The issue lists seasonal greening only as a trap
  to look out for. The control makes it a number.
* Everything runs on the Phase 4 grid grown by a margin (``GRID_MARGIN_PX``).
  The ring lies outside the Phase 4 grid, which hugs the perimeter. Growing by
  whole pixels keeps the pixels lined up.
* ``valid_fraction`` counts pixels inside the perimeter, not the whole grid.
  Half the Palisades grid is Pacific Ocean, which the SCL mask always drops: a
  cloudless month would score about 0.5.
* ``recovery_by_class`` takes one month, not the whole series, so each month can
  be saved as soon as it is done.
* A class that has no pixels in a zone gets no row. In Phase 10, 0 hectares was
  a fact. Here, the median of nothing isn't one.

What is done for you vs. what you write
---------------------------------------
* Done: constants, ``Baseline``, ``month_starts``, ``pad_classes``,
  ``load_baseline``, ``series_items``, ``month_keys``, ``to_fact_recovery``,
  ``write_fact_recovery``, ``run_recovery``.
* YOU DECIDE: ``SERIES_CHUNKS``, ``MIN_VALID_FRACTION``.
* YOU WRITE: ``stac.search_series`` and, here, ``load_series``,
  ``conversions_by_date``, ``series_nbr``, ``monthly_composite``,
  ``recovery_ratio``, ``recovery_by_class``, ``compute_months``.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import dask
import geopandas as gpd
import numpy as np
import odc.stac  # noqa: F401  (call it as odc.stac.load, as in Phase 2: a test spies on it)
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr

from burnsev import stac
from burnsev.clean import KEEP, NODATA, read_scale_offset, scl_mask, to_reflectance  # noqa: F401
from burnsev.config import FireConfig
from burnsev.crs import assert_crs  # noqa: F401  (you will need it)
from burnsev.export import PIPELINE_INDEX, WHOLE_FIRE_ZONE, _check_thresholds
from burnsev.indices import unburned_buffer
from burnsev.load import BANDS, RESAMPLING, as_pystac_items, assert_lazy  # noqa: F401
from burnsev.output import atomic_path
from burnsev.pipeline import OUTPUT_NAMES, gather_items, read_perimeter
from burnsev.schema import TABLES, check_foreign_keys, conform
from burnsev.severity import NIR, NODATA_CLASS, SWIR2, nbr, perimeter_mask  # noqa: F401
from burnsev.validate import open_classes
from burnsev.zones import pixel_weights  # noqa: F401  (you will need it)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# YOU DECIDE: the chunk tuning you deferred in Phase 2
# --------------------------------------------------------------------------
# ``time: 1`` stays: one date is one file on S3, and a month must be readable
# without touching its neighbours. x and y are yours. The padded Palisades grid
# is 773 x 1078 pixels, so 1024 cuts off a 54-pixel sliver: one more read per
# band and date, for almost nothing. Time a few values with
#   python scripts/recovery_series.py configs/palisades.toml --end 2025-04-30 --fresh --chunk N
# and write what you measured next to the number you keep.
SERIES_CHUNKS: dict[str, int] = {"time": 1, "x": 1024, "y": 1024}

# --------------------------------------------------------------------------
# YOU DECIDE: when is a month too cloudy to believe?
# --------------------------------------------------------------------------
# Share of the perimeter with at least one clear look that month. Coastal
# southern California has "June gloom": expect low values in May and June.
# Choose before you see the curves, and write your reason here.
MIN_VALID_FRACTION = 0.5 #below half, the median flags whichever pixels are clear

# Looser than Phase 1's 20 %: that is the cloud over a 110 km tile. We mask
# pixel by pixel, so a 50 % cloudy tile may still show the whole fire.
SERIES_MAX_CLOUD = 60.0

# Below this NBR loss, R(t) divides by almost nothing. Well under 0.1, where
# class 1 starts, so no burned pixel is lost.
MIN_LOSS = 0.05

CONTROL_INNER_M, CONTROL_OUTER_M = 200.0, 2200.0  # the ring of Phase 8
GRID_MARGIN_PX = 115  # 2300 m at 20 m: room for the ring

RECOVERY_COLUMNS = (
    "zone_id",            # str
    "class_id",           # int64, 0..n_classes-1 (never NODATA_CLASS)
    "month",              # datetime.date, the first of the month
    "n_pixels",           # int64, pixels of this class in this zone, cloudy or not
    "median_nbr",         # float64, NaN if none was clear
    "control_nbr",        # float64, median NBR of the unburned ring that month
    "recovery",           # float64, NaN for class 0
    "recovery_adjusted",  # float64, NaN for class 0 or without a clear control
    "valid_fraction",     # float64, clear pixels / n_pixels
)


class Baseline(NamedTuple):
    """What every month is compared with. All on one grid, all in memory.

    nbr_pre, nbr_post : float32, the two scenes Phase 4 used
    classes : uint8, Phase 4's severity classes, NODATA_CLASS in the margin
    within : bool, the rasterized perimeter
    control : bool, the unburned ring
    """

    nbr_pre: xr.DataArray
    nbr_post: xr.DataArray
    classes: xr.DataArray
    within: xr.DataArray
    control: xr.DataArray


# --------------------------------------------------------------------------
# Helpers (done for you)
# --------------------------------------------------------------------------

def month_starts(start: date, end: date) -> pd.DatetimeIndex:
    """The first day of every month from ``start``'s to ``end``'s, both included."""
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    return pd.date_range(start.replace(day=1), end, freq="MS", unit="ns")


def pad_classes(classes: xr.DataArray, pixels: int = GRID_MARGIN_PX) -> xr.DataArray:
    """``classes`` on a grid ``pixels`` larger on every side, NODATA_CLASS in the margin."""
    grid = classes.odc.geobox.pad(pixels, pixels)
    values = np.pad(classes.to_numpy(), pixels, constant_values=NODATA_CLASS)
    return wrap_xr(values, grid)


# --------------------------------------------------------------------------
# YOU WRITE: 1. the time stack, on a grid that already exists
# --------------------------------------------------------------------------

def load_series(
    items: Sequence[dict],
    grid: GeoBox,
    *,
    bands: Sequence[str] = BANDS,
    chunks: Mapping[str, int] | None = None,
    resampling: Mapping[str, str] | None = None,
) -> xr.Dataset:
    """Lazily load every date in ``items`` onto exactly ``grid``. Raw DNs, as in Phase 2.

    What is new since ``load_bands``: there you described a grid (CRS, resolution,
    AOI) and odc-stac built one. Here the grid is given. A series that is "about
    the same" as the severity map, half a pixel off, would mix neighbours'
    classes, and nothing would crash.

    Rules (the tests check each one)
    --------------------------------
    1. ``items`` empty -> ``ValueError``.
    2. ``grid`` has no CRS or a geographic one -> ``ValueError``.
    3. A band without a resampling method -> ``ValueError`` naming it.
       ``None`` means the module's ``RESAMPLING``.
    4. The result's ``.odc.geobox`` EQUALS ``grid``: transform, shape and CRS.
       Check it yourself before returning, else ``ValueError``.
    5. One time step per day, also when two tiles cover the fire.
    6. One chunk per date, everything still lazy. ``chunks=None`` means
       ``SERIES_CHUNKS``.

    Hint: ``odc.stac.load`` takes ``geobox=``. It replaces ``crs``,
    ``resolution`` and ``geopolygon``; passing both is an error.
    """
    if not items:
        raise ValueError("No items to load: items is empty.")
    if not grid.crs or grid.crs.geographic:
        raise ValueError("Grid must have a projected CRS")

    if chunks is None:
        chunks = SERIES_CHUNKS

    if resampling is None:
        resampling = RESAMPLING

    for band in bands:
        if band not in resampling:
            raise ValueError(f"No resampling method for band {band}")

    ds = odc.stac.load(
        as_pystac_items(items),
        bands=bands,
        geobox=grid,
        chunks=chunks,
        resampling=resampling,
        groupby="solar_day",  # two tiles of one overpass -> one time step
    )

    if ds.odc.geobox != grid:
        raise ValueError("Resulting dataset's geobox does not match the provided grid")

    return ds


# --------------------------------------------------------------------------
# YOU WRITE: 2. each date's own conversion
# --------------------------------------------------------------------------

def conversions_by_date(items: Sequence[dict], band: str) -> dict[date, tuple[float, float]]:
    """``{acquisition date: (scale, offset)}`` for ``band``.

    Why per date: in January 2022 ESA started storing DN + 1000 (the offset
    from Phase 3). A stack that crosses such a change, with ONE offset for all
    of it, has a jump that looks exactly like a burn or a recovery. Phase 5
    could read the first item's numbers; twenty months can't.

    Rules
    -----
    * Read every item with ``read_scale_offset`` (its errors propagate).
    * Two tiles of one date that disagree -> ``ValueError`` naming the date:
      ``load_series`` has already merged them into one image.
    """
    result: dict[date, tuple[float, float]] = {}
    for it in items:
        acq_date = pd.Timestamp(it["properties"]["datetime"]).date()
        scale, offset = read_scale_offset(it, band)
        if acq_date in result:
            if result[acq_date] != (scale, offset):
                raise ValueError(f"Conflicting scale/offset for date {acq_date}")
        result[acq_date] = (scale, offset)
    return result


# --------------------------------------------------------------------------
# YOU WRITE: 3. DNs -> NBR, every date with its own cloud mask
# --------------------------------------------------------------------------

def series_nbr(
    ds: xr.Dataset, items: Sequence[dict], *, keep: Sequence[int] = KEEP
) -> xr.DataArray:
    """NBR per date, NaN where that date isn't clear.

    What is new since ``clean_pair``: there, a pixel had to be clear in BOTH
    images. Here each date stands alone. Requiring a clear view in all of forty
    dates would leave nothing.

    Rules
    -----
    * NaN where the date's SCL is not in ``keep``, or either band is nodata.
    * Each date is converted with its own numbers (``conversions_by_date``). A
      date in ``ds`` that no item has -> ``ValueError`` naming it.
    * float32, dims ``(time, y, x)``, same grid and times, still lazy.

    Hints
    -----
    * ``scl_mask``, ``to_reflectance`` and ``nbr`` all work on a 3-D stack.
    * ``to_reflectance`` computes ``da * scale + offset``. What happens if
      ``scale`` is a DataArray with one value per ``time``?
    * ``pd.Timestamp(t).date()`` turns a time coordinate into a date.
    """
    clear = scl_mask(ds["scl"], keep=keep)
    days = [pd.Timestamp(t).date() for t in ds.time.values]

    def reflectance(band: str) -> xr.DataArray:
        # Each band has its own numbers, so look them up per band.
        conversions = conversions_by_date(items, band)
        for day in days:
            if day not in conversions:
                raise ValueError(f"No item found for date {day}")

        # One value per time step: xarray lines them up with ds on "time".
        time_coord = {"time": ds.time}
        scale = xr.DataArray([conversions[d][0] for d in days], coords=time_coord, dims="time")
        offset = xr.DataArray([conversions[d][1] for d in days], coords=time_coord, dims="time")
        return to_reflectance(ds[band], scale, offset, NODATA).where(clear)

    return nbr(reflectance(NIR), reflectance(SWIR2)).transpose("time", "y", "x")


# --------------------------------------------------------------------------
# YOU WRITE: 4. one image per month
# --------------------------------------------------------------------------

def monthly_composite(
    series: xr.DataArray,
    months: pd.DatetimeIndex,
    *,
    within: xr.DataArray,
    min_valid_frac: float = MIN_VALID_FRACTION,
) -> xr.Dataset:
    """Median NBR per month, and how much of the fire it shows.

    Why a median: the SCL mask misses thin cloud and shadow edges. One bad date
    out of five moves a mean. It doesn't move a median.

    Parameters
    ----------
    series : from ``series_nbr``, dims (time, y, x)
    months : from ``month_starts``
    within : bool, dims (y, x): the pixels ``valid_fraction`` counts

    Returns a Dataset with a ``month`` dimension equal to ``months``:

        nbr             (month, y, x)  float32  median of the clear dates
        valid_fraction  (month)        float    share of ``within`` that has a value
        reliable        (month)        bool     valid_fraction >= min_valid_frac

    Rules
    -----
    * A month with no clear pixel, or with no scene at all, is NaN with
      ``valid_fraction`` 0. Never filled from its neighbours, never left out:
      a gap in a chart must look like a gap.
    * Unreliable months keep their values. Flag them; hiding them is up to the
      report.
    * March 2025 and March 2026 are two months.
    * Dates outside ``months`` are ignored.
    * ``within`` not bool -> ``TypeError``; on another grid, or without a True
      pixel -> ``ValueError``. ``min_valid_frac`` outside 0..1 -> ``ValueError``.
    * Same grid as ``series``. All lazy, and computing one month reads only that
      month's dates.

    Hints
    -----
    * A Python loop over ``months`` and one ``xr.concat`` is fine here.
    * Try ``median("time")`` on a selection with zero dates before you rely on it.
    * ``xr.full_like`` keeps the grid and stays lazy.
    * ``time.dt.month`` alone breaks one of the rules. Which?
    * "All-NaN slice" warnings during compute are expected: those pixels are
      supposed to be NaN.
    """
    if within.dtype != bool:
        raise TypeError("`within` must be bool")
    if within.odc.geobox != series.odc.geobox:
        raise ValueError("`within` must have the same spatial grid as `series`")
    if not 0 <= min_valid_frac <= 1:
        raise ValueError("`min_valid_frac` must be between 0 and 1")
    n_within = int(within.sum())
    if n_within == 0:
        raise ValueError("`within` has no True pixel")

    times = series.time.values
    images, fractions = [], []
    for month in months:
        # From the 1st up to, not including, the next 1st: keeps the year, and
        # all of the last day.
        in_month = (times >= month.to_datetime64()) & (
            times < (month + pd.offsets.MonthBegin(1)).to_datetime64()
        )
        if in_month.any():
            image = series.isel(time=in_month).median("time")
        else:  # no scene: an all-NaN image, so the fraction below becomes 0
            image = xr.full_like(series.isel(time=0, drop=True), np.nan)
        images.append(image)
        fractions.append((image.notnull() & within).sum() / n_within)

    # xr.concat keeps one lazy piece per month; nothing is read here.
    month_dim = pd.Index(months, name="month")
    valid_fraction = xr.concat(fractions, dim=month_dim)
    return xr.Dataset(
        {
            "nbr": xr.concat(images, dim=month_dim),
            "valid_fraction": valid_fraction,
            "reliable": valid_fraction >= min_valid_frac,
        }
    )


# --------------------------------------------------------------------------
# YOU WRITE: 5. the recovery ratio, per pixel
# --------------------------------------------------------------------------

def recovery_ratio(
    nbr_now: xr.DataArray,
    nbr_pre: xr.DataArray,
    nbr_post: xr.DataArray,
    *,
    season_now: float = 0.0,
    season_post: float = 0.0,
    min_loss: float = MIN_LOSS,
) -> xr.DataArray:
    r"""How much of the NBR lost in the fire has come back.

    Write it as a loss that shrinks, and the season fits in:

        loss_post = (NBR_pre + season_post) - NBR_post
        loss_now  = (NBR_pre + season_now)  - NBR_now
        R = 1 - loss_now / loss_post

    ``NBR_pre + season`` is what this pixel would show had it never burned: its
    own pre-fire value plus the change the control pixels saw since then.
    With both seasons 0 this is the issue's formula. Show that on paper first:

        R(t) = \frac{NBR(t) - NBR_{post}}{NBR_{pre} - NBR_{post}}

    Example: pre 0.6, post -0.6, now -0.3. R = 1 - 0.9/1.2 = 0.25. If unburned
    land rose by 0.2 meanwhile, R = 1 - 1.1/1.2 = 0.083: most of it was spring.

    Rules
    -----
    * Different grids -> ``ValueError``.
    * NaN in any input -> NaN. ``loss_post < min_loss`` -> NaN (it didn't
      burn, so there is nothing to recover). Never ``inf``.
    * No clipping. R < 0 (still getting worse) and R > 1 (greener than before)
      are findings.
    * float32, same grid.
    """
    if nbr_now.odc.geobox != nbr_pre.odc.geobox or nbr_now.odc.geobox != nbr_post.odc.geobox:
        raise ValueError("All input arrays must have the same spatial grid")
    if nbr_now.dtype != np.float32 or nbr_pre.dtype != np.float32 or nbr_post.dtype != np.float32:
        raise TypeError("All input arrays must be float32")
    
    loss_post = (nbr_pre + season_post) - nbr_post
    loss_now = (nbr_pre + season_now) - nbr_now
    recovery = 1 - loss_now / loss_post
    recovery = recovery.where(loss_post >= min_loss)
    return recovery


# --------------------------------------------------------------------------
# YOU WRITE: 6. one month -> rows
# --------------------------------------------------------------------------

def recovery_by_class(
    nbr_now: xr.DataArray,
    month: date,
    base: Baseline,
    *,
    zones: gpd.GeoDataFrame | None = None,
    n_classes: int = 5,
) -> pd.DataFrame:
    """Summarise one month per zone and severity class, as ``RECOVERY_COLUMNS``.

    ``nbr_now`` is one month of ``monthly_composite``'s ``nbr``, in memory.

    Rules
    -----
    * ``nbr_now`` not on the baseline's grid -> ``ValueError``. ``zones`` in
      another CRS -> ``assert_crs`` raises. Check both before any work.
    * Zones: first ``WHOLE_FIRE_ZONE``, the whole perimeter. Then each of
      ``zones``, in order, by pixel centre (``pixel_weights(..., "centre")``).
      Only pixels inside ``base.within`` count.
    * Classes 0..n_classes-1 in order. No pixels of that class in that zone ->
      no row. Pixels, but all cloudy this month -> a row with NaN and
      ``valid_fraction`` 0. NODATA_CLASS never gets a row.
    * ``median_nbr``: over the clear pixels.
    * ``recovery``, ``recovery_adjusted``: the median of the per-pixel
      ``recovery_ratio``. NaN for class 0, which is "unburned".
    * The season is measured on ``base.control``, and compares each image with
      the pre-fire one. A control pixel counts only where both images are clear:

          season_now  = median(nbr_now  - nbr_pre)  over control
          season_post = median(nbr_post - nbr_pre)  over control

    * ``control_nbr`` = median of ``nbr_now`` over control: the same number on
      every row. No clear control pixel -> ``control_nbr`` and
      ``recovery_adjusted`` are NaN, and ``recovery`` still works.
    * One month without any clear pixel is fine: no exception.

    Think about: Phase 10 needed "exact" pixel weights. Why is "centre" good
    enough here? (Two reasons: what is a median, and what has to add up?)

    Hints
    -----
    * Compute both ratio rasters once for the whole image, then only select.
    * ``np.median`` of an empty array warns and gives NaN. A tiny helper that
      drops NaN first and returns NaN for nothing saves you five ``if``s.
    """
    grid = base.classes.odc.geobox
    if nbr_now.odc.geobox != grid:
        raise ValueError("`nbr_now` must be on the baseline's grid")
    if zones is not None:
        assert_crs(zones, grid.crs)

    def median(values: np.ndarray) -> float:
        """Median of the values that aren't NaN; NaN if there are none."""
        values = values[~np.isnan(values)]
        return float(np.median(values)) if values.size else float("nan")

    now, pre, post = (a.to_numpy() for a in (nbr_now, base.nbr_pre, base.nbr_post))
    classes, within, control = (a.to_numpy() for a in (base.classes, base.within, base.control))

    # Subtract first, then take the median: a pixel that is cloudy in either
    # image is NaN in the difference and drops out of both sides.
    control_nbr = median(now[control])
    season_now = median((now - pre)[control])
    season_post = median((post - pre)[control])

    # Without a clear control pixel the season is NaN, and so is all of `adjusted`.
    recovery = recovery_ratio(nbr_now, base.nbr_pre, base.nbr_post).to_numpy()
    adjusted = recovery_ratio(
        nbr_now, base.nbr_pre, base.nbr_post, season_now=season_now, season_post=season_post
    ).to_numpy()

    areas = [(WHOLE_FIRE_ZONE, within)]
    if zones is not None:
        for zone_id, geom in zip(zones["zone_id"], zones.geometry):
            pixels = pixel_weights(geom, grid, "centre")
            in_zone = np.zeros(grid.shape, dtype=bool)
            in_zone[pixels.row, pixels.col] = True
            areas.append((zone_id, in_zone & within))

    rows = []
    for zone_id, area in areas:
        for class_id in range(n_classes):
            selected = area & (classes == class_id)
            n_pixels = int(selected.sum())
            if n_pixels == 0:
                continue
            values = now[selected]
            burned = class_id != 0
            rows.append({
                "zone_id": zone_id,
                "class_id": class_id,
                "month": month,
                "n_pixels": n_pixels,
                "median_nbr": median(values),
                "control_nbr": control_nbr,
                "recovery": median(recovery[selected]) if burned else float("nan"),
                "recovery_adjusted": median(adjusted[selected]) if burned else float("nan"),
                "valid_fraction": float((~np.isnan(values)).mean()),
            })
    return pd.DataFrame(rows, columns=list(RECOVERY_COLUMNS))


# --------------------------------------------------------------------------
# YOU WRITE: 7. the long part, in a way that survives a crash
# --------------------------------------------------------------------------

def compute_months(
    monthly: xr.Dataset,
    base: Baseline,
    part_dir: str | Path,
    keys: Mapping[pd.Timestamp, str],
    *,
    zones: gpd.GeoDataFrame | None = None,
    n_classes: int = 5,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Read, summarise and save one month at a time. All rows, in month order.

    Each month becomes ``part_dir / f"{month:%Y-%m}_{keys[month]}.parquet"``. The
    key is a fingerprint of everything that went into it (``month_keys``), so:

        file exists       -> same inputs, already done: read it, skip the month
        key has changed   -> another file name: compute it again

    A dropped connection in month 14 costs you one month, not fourteen.

    Rules
    -----
    * One month in memory at a time. ``monthly`` as a whole is never computed.
    * Each source pixel of a month is read once: ``nbr``, ``valid_fraction`` and
      ``reliable`` come out of ONE compute.
    * Save a month before starting the next, through ``atomic_path``. A half
      written file would look finished next time.
    * ``overwrite=True`` computes every month again (use it after changing
      code: the key can't see that).
    * A month that is not ``reliable`` -> WARNING with the month as YYYY-MM.
      A month with no scenes is not an error.
    * Nothing is caught here: a failing read must stop the run.
    * The result has ``RECOVERY_COLUMNS`` and index 0..n-1, and is the same
      whether months were computed or read back.

    Hints
    -----
    * ``monthly.sel(month=m).compute()`` gives you a small in-memory Dataset.
    * ``pd.concat`` of frames read from Parquet: ``month`` comes back as
      ``datetime.date`` if you put ``datetime.date`` in.
    """
    out_dir = Path(part_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for m in pd.DatetimeIndex(monthly["month"].values):
        path = out_dir / f"{m:%Y-%m}_{keys[m]}.parquet"
        if path.exists() and not overwrite:
            frames.append(pd.read_parquet(path))
            continue

        # One compute for nbr, valid_fraction and reliable: they share the same reads.
        ds_m = monthly.sel(month=m).compute()
        if not bool(ds_m["reliable"]):
            logger.warning(
                "Month %s is not reliable: %.0f%% of the fire is clear",
                f"{m:%Y-%m}", 100 * float(ds_m["valid_fraction"]),
            )

        df = recovery_by_class(ds_m["nbr"], m.date(), base, zones=zones, n_classes=n_classes)
        with atomic_path(path) as tmp:  # saved before the next month starts
            df.to_parquet(tmp, index=False)
        frames.append(df)

    if not frames:
        return pd.DataFrame(columns=list(RECOVERY_COLUMNS))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Wiring (done for you)
# --------------------------------------------------------------------------

def load_baseline(
    config: FireConfig, *, exclude: gpd.GeoDataFrame | None = None, margin_px: int = GRID_MARGIN_PX
) -> tuple[Baseline, tuple[str, ...]]:
    """The baseline of a fire that Phase 5 already ran, and the item ids behind it.

    The scenes come from ``provenance.json``, not from a fresh ``select_scenes``:
    recovery must start from the same image the severity classes came from.
    ``exclude``: land that can't be control (built-up blocks, another burn).
    """
    fire_dir = Path(config.out_dir) / config.name
    classes = pad_classes(open_classes(fire_dir / OUTPUT_NAMES["severity"]), margin_px)
    aoi, perimeter = read_perimeter(config.perimeter, config.crs)
    assert_crs(classes, config.crs)

    record = json.loads((fire_dir / OUTPUT_NAMES["provenance"]).read_text(encoding="utf-8"))
    ids = {side: record["scenes"][side] for side in ("pre", "post")}
    found = {item["id"]: item for item in gather_items(config, aoi)}
    missing = [i for side in ids.values() for i in side if i not in found]
    if missing:
        raise ValueError(f"{config.name}: scenes in provenance.json not found by the search: {missing}")
    items = [found[i] for side in ids.values() for i in side]

    pair = series_nbr(load_series(items, classes.odc.geobox), items, keep=config.keep)
    if pair.sizes["time"] != 2:
        raise RuntimeError(f"{config.name}: expected 2 dates, got {pair.sizes['time']}")
    pre, post = dask.compute(pair.isel(time=0, drop=True), pair.isel(time=1, drop=True))

    if exclude is not None:
        exclude = exclude.to_crs(config.crs)
    ring = unburned_buffer(perimeter, CONTROL_INNER_M, CONTROL_OUTER_M, exclude=exclude)
    base = Baseline(pre, post, classes, perimeter_mask(perimeter, classes), perimeter_mask(ring, classes))
    return base, tuple(item["id"] for item in items)


def series_items(config: FireConfig, start: date, end: date, *, max_cloud: float) -> list[dict]:
    """The series' items: ``config.items`` filtered by date, or a live search."""
    if config.items is not None:
        return [i for i in stac.load_items(config.items) if start <= stac.acquisition_date(i) <= end]
    aoi, _ = read_perimeter(config.perimeter, config.crs)
    return stac.search_series(aoi, start, end, max_cloud=max_cloud)


def month_keys(items: Sequence[dict], months: pd.DatetimeIndex, params: Mapping) -> dict[pd.Timestamp, str]:
    """A short hash per month of its item ids and ``params``.

    A new scene in the running month changes that month's key and no other.
    """
    ids: dict[str, list[str]] = {}
    for item in items:
        ids.setdefault(f"{stac.acquisition_date(item):%Y-%m}", []).append(item["id"])
    return {
        month: hashlib.sha256(
            json.dumps([sorted(ids.get(f"{month:%Y-%m}", [])), params], sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
        for month in months
    }


def to_fact_recovery(config: FireConfig, rows: pd.DataFrame) -> pd.DataFrame:
    """Add the key columns ``fact_recovery`` needs."""
    return rows.assign(
        fire_id=config.name,
        class_key=[f"{PIPELINE_INDEX}:{k}" for k in rows["class_id"]],
    )[list(TABLES["fact_recovery"].schema.names)]


def write_fact_recovery(fact: pd.DataFrame, tables_dir: str | Path) -> Path:
    """Check ``fact`` against the contract and the dimensions on disk, then write it.

    The dimensions come from ``burnsev batch``: run that first, with the same
    fires and zones.
    """
    tables_dir = Path(tables_dir)
    typed = {name: pq.read_table(tables_dir / f"{name}.parquet")
             for name in ("dim_fire", "dim_zone", "dim_severity_class")}
    typed["fact_recovery"] = conform(fact, "fact_recovery")
    check_foreign_keys(typed)
    path = tables_dir / "fact_recovery.parquet"
    with atomic_path(path) as tmp:
        pq.write_table(typed["fact_recovery"], tmp)
    return path


def run_recovery(
    config: FireConfig,
    start: date,
    end: date,
    *,
    zones: gpd.GeoDataFrame | None = None,
    exclude: gpd.GeoDataFrame | None = None,
    max_cloud: float = SERIES_MAX_CLOUD,
    min_valid_frac: float = MIN_VALID_FRACTION,
    chunks: Mapping[str, int] | None = None,
    margin_px: int = GRID_MARGIN_PX,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Everything for one fire, as ``fact_recovery`` rows. Run ``burnsev batch`` first."""
    _check_thresholds(config)
    base, base_ids = load_baseline(config, exclude=exclude, margin_px=margin_px)
    items = series_items(config, start, end, max_cloud=max_cloud)
    logger.info("%s: %d items from %s to %s", config.name, len(items), start, end)

    if zones is not None:  # only this fire's, as in to_fact_zone_area
        _, perimeter = read_perimeter(config.perimeter, config.crs)
        zones = zones[zones.intersects(perimeter.to_crs(zones.crs).union_all())].to_crs(config.crs)

    grid = base.classes.odc.geobox
    series = series_nbr(load_series(items, grid, chunks=chunks), items, keep=config.keep)
    months = month_starts(start, end)
    monthly = monthly_composite(series, months, within=base.within, min_valid_frac=min_valid_frac)

    def digest(array: np.ndarray) -> str:
        return hashlib.sha256(array.tobytes()).hexdigest()

    keys = month_keys(items, months, {
        "baseline": base_ids, "grid": [list(grid.shape), list(grid.affine)[:6], str(grid.crs)],
        "classes": digest(base.classes.to_numpy()), "within": digest(base.within.to_numpy()),
        "control": digest(base.control.to_numpy()), "keep": config.keep, "min_loss": MIN_LOSS,
        "zones": None if zones is None else
        [zones["zone_id"].tolist(), hashlib.sha256(b"".join(zones.geometry.to_wkb())).hexdigest()],
    })
    rows = compute_months(monthly, base, Path(config.out_dir) / config.name / "recovery", keys,
                          zones=zones, n_classes=len(config.thresholds) + 1, overwrite=overwrite)
    return to_fact_recovery(config, rows)
