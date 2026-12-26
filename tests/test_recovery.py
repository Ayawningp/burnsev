"""Phase 11 test gates, part 1: each function on its own (offline, hand-computed).

``recovery_scene`` in conftest.py is a fire that recovers on schedule: read the
table above it first. The other rasters here are 4 x 4 pixels.
"""
import socket
import tracemalloc
from copy import deepcopy
from datetime import date

import dask
import dask.array as da
import geopandas as gpd
import numpy as np
import odc.stac
import pandas as pd
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr, xr_coords
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from burnsev import stac
from burnsev.crs import CRSMismatchError
from burnsev.export import WHOLE_FIRE_ZONE
from burnsev.load import RESAMPLING, assert_lazy
from burnsev.recovery import (
    MIN_LOSS,
    RECOVERY_COLUMNS,
    SERIES_CHUNKS,
    Baseline,
    conversions_by_date,
    load_series,
    month_starts,
    monthly_composite,
    recovery_by_class,
    recovery_ratio,
    series_nbr,
)
from burnsev.severity import NODATA_CLASS
from burnsev.stac import NoSceneError, search_series

UTM = "EPSG:32611"
NAN = float("nan")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def grid(n=4, x0=360000.0, crs=UTM):
    return GeoBox((n, n), from_origin(x0, 3770120.0, 20, 20), crs)


def image(values, geobox=None, dtype="float32"):
    values = np.asarray(values)
    if values.ndim == 0:
        values = np.full((4, 4), values)
    return wrap_xr(values.astype(dtype), geobox or grid(len(values)))


def stack(by_day, geobox=None):
    """{"2025-03-08": value or 4 x 4 array} -> a lazy (time, y, x) series, one chunk per date."""
    geobox = geobox or grid()
    arrays = [np.broadcast_to(np.asarray(v, "float32"), geobox.shape) for v in by_day.values()]
    data = da.stack([da.from_array(np.array(a), chunks=-1) for a in arrays])
    return xr.DataArray(data, dims=("time", "y", "x"),
                        coords={"time": pd.DatetimeIndex(list(by_day)) + pd.Timedelta("18:45:00"),
                                **xr_coords(geobox)})


EVERYWHERE = image(True, dtype=bool)


# ============================================================ search_series

L_SHAPE = Polygon([(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)])  # its hull covers (1.4, 1.4)


def item(item_id, when, bounds=(-1, -1, 4, 4)):
    return {"id": item_id, "properties": {"datetime": when, "eo:cloud_cover": 5.0},
            "geometry": box(*bounds).__geo_interface__}


@pytest.fixture
def aoi():
    return gpd.GeoSeries([L_SHAPE], crs="EPSG:4326")


@pytest.fixture
def fake_search(monkeypatch):
    """Replace the network call; returns the list of calls and the items to hand out."""
    calls, found = [], []

    def search(aoi, start, end, *, max_cloud=20.0, **kwargs):
        calls.append((start, end, max_cloud))
        return list(found)

    monkeypatch.setattr(stac, "search_items", search)
    return calls, found


def test_series_sorted_and_unique(aoi, fake_search):
    calls, found = fake_search
    found += [item("c", "2025-04-01T18:45:00Z"), item("b", "2025-03-01T18:45:00Z"),
              item("a", "2025-03-01T18:45:00Z"), item("c", "2025-04-01T18:45:00Z")]
    got = search_series(aoi, date(2025, 3, 1), date(2025, 4, 30), max_cloud=55.0)
    assert [i["id"] for i in got] == ["a", "b", "c"]
    assert calls == [(date(2025, 3, 1), date(2025, 4, 30), 55.0)]


def test_series_drops_items_that_only_touch_the_hull(aoi, fake_search):
    fake_search[1].extend([item("hull_only", "2025-03-01T00:00:00Z", (1.2, 1.2, 1.5, 1.5)),
                           item("half", "2025-03-02T00:00:00Z", (-1, -1, 0.5, 0.5))])
    got = search_series(aoi, date(2025, 3, 1), date(2025, 3, 31))
    assert [i["id"] for i in got] == ["half"]  # covers part of the fire: still useful


def test_series_nothing_found(aoi, fake_search):
    with pytest.raises(NoSceneError, match="2025-03-01.*2025-03-31.*60"):
        search_series(aoi, date(2025, 3, 1), date(2025, 3, 31), max_cloud=60.0)


def test_series_checks_input_before_searching(aoi, fake_search):
    with pytest.raises(ValueError):
        search_series(aoi, date(2025, 4, 1), date(2025, 3, 1))
    with pytest.raises(CRSMismatchError):
        search_series(aoi.set_crs(UTM, allow_override=True), date(2025, 3, 1), date(2025, 4, 1))
    assert fake_search[0] == []


# ============================================================ load_series

@pytest.fixture(scope="module")
def scene_grid():
    """Covers the synthetic AOI plus 200 m, on the 20 m grid."""
    return GeoBox((50, 70), from_origin(359800, 3770800, 20, 20), UTM)


@pytest.fixture
def raw(recovery_scene, scene_grid):
    return load_series(recovery_scene["items"], scene_grid)


def test_load_series_is_on_exactly_the_given_grid(raw, scene_grid):
    assert raw.odc.geobox == scene_grid
    assert raw.odc.geobox.affine == scene_grid.affine


def test_load_series_keeps_a_grid_that_is_off_the_pixel_lattice(recovery_scene):
    """7 m off Sentinel's own lattice. The given grid wins, whatever the source looks like."""
    shifted = GeoBox((10, 10), from_origin(360007, 3770407, 20, 20), UTM)
    assert load_series(recovery_scene["items"], shifted).odc.geobox == shifted


def test_load_series_one_lazy_chunk_per_date(raw):
    assert_lazy(raw)
    assert raw.sizes["time"] == 7  # 14 items: two tiles per day
    assert raw.chunks["time"] == (1,) * 7


def test_load_series_uses_the_chunks_it_is_given(recovery_scene, scene_grid):
    ds = load_series(recovery_scene["items"], scene_grid, chunks={"time": 1, "x": 40, "y": 40})
    assert ds.chunks["x"] == (40, 30)
    assert SERIES_CHUNKS["time"] == 1


def test_load_series_passes_explicit_resampling(recovery_scene, scene_grid, monkeypatch):
    seen, real = {}, odc.stac.load

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(odc.stac, "load", spy)
    load_series(recovery_scene["items"], scene_grid)
    assert seen["resampling"] == RESAMPLING


def test_load_series_checks_the_grid_it_got(recovery_scene, scene_grid, monkeypatch):
    """If odc-stac ever returned a grid half a pixel off, this is where it must stop."""
    real = odc.stac.load

    def half_a_pixel_off(*args, **kwargs):
        ds = real(*args, **kwargs)
        return ds.assign_coords(x=ds.x + 10)

    monkeypatch.setattr(odc.stac, "load", half_a_pixel_off)
    with pytest.raises(ValueError):
        load_series(recovery_scene["items"], scene_grid)


def test_load_series_rejects_bad_input(recovery_scene, scene_grid):
    items = recovery_scene["items"]
    with pytest.raises(ValueError, match="empty"):
        load_series([], scene_grid)
    with pytest.raises(ValueError, match="scl"):
        load_series(items, scene_grid, resampling={"nir08": "bilinear", "swir22": "bilinear"})
    with pytest.raises(ValueError):
        load_series(items, GeoBox((5, 5), from_origin(-118.6, 34.1, 0.001, 0.001), "EPSG:4326"))
    with pytest.raises(ValueError):
        load_series(items, GeoBox((5, 5), from_origin(0, 0, 20, 20), None))


# ============================================================ conversions_by_date

def test_conversions_differ_between_dates(recovery_scene):
    got = conversions_by_date(recovery_scene["items"], "nir08")
    assert len(got) == 7
    assert got[date(2025, 6, 6)] == (0.0001, -0.1)
    assert got[date(2025, 6, 16)] == (0.0001, 0.0)


def test_conversions_two_tiles_of_one_date_disagree(recovery_scene):
    items = deepcopy(recovery_scene["items"])
    items[-1]["assets"]["nir08"]["raster:bands"][0]["offset"] = -0.1
    with pytest.raises(ValueError, match="2025-06-16"):
        conversions_by_date(items, "nir08")
    assert len(conversions_by_date(items, "swir22")) == 7


def test_conversions_missing_offset_is_an_error(recovery_scene):
    items = deepcopy(recovery_scene["items"])
    del items[3]["assets"]["swir22"]["raster:bands"][0]["offset"]
    with pytest.raises(ValueError, match="swir22"):
        conversions_by_date(items, "swir22")


# ============================================================ series_nbr

def at(series, day, x, y=3770300):
    return series.sel(time=day).sel(x=x, y=y, method="nearest").to_numpy().ravel()


def test_series_nbr_layout(raw, recovery_scene, scene_grid):
    got = series_nbr(raw, recovery_scene["items"])
    assert isinstance(got.data, da.Array), "still lazy"
    assert got.dims == ("time", "y", "x") and got.dtype == np.float32
    assert got.odc.geobox == scene_grid
    assert (got.time.values == raw.time.values).all()


def test_series_nbr_values(raw, recovery_scene):
    got = series_nbr(raw, recovery_scene["items"]).compute()
    for day, west, east in (("2024-12-28", 0.6, 0.6), ("2025-02-06", -0.6, 0.2), ("2025-03-08", -0.3, 0.4)):
        assert at(got, day, 360200) == pytest.approx([west], abs=1e-3)
        assert at(got, day, 360800) == pytest.approx([east], abs=1e-3)


def test_series_nbr_each_date_has_its_own_offset(raw, recovery_scene):
    """Same land, two processing baselines: NBR must agree. One offset for all gives a fake jump."""
    got = series_nbr(raw, recovery_scene["items"]).compute()
    for day in ("2025-06-06", "2025-06-16"):
        east = got.sel(time=day).sel(x=slice(360600, 360900), y=slice(3770500, 3770100)).to_numpy()
        assert np.nanmin(east) == pytest.approx(0.6, abs=1e-3), day
        assert np.nanmax(east) == pytest.approx(0.6, abs=1e-3), day


def test_series_nbr_each_date_has_its_own_mask(raw, recovery_scene):
    share = series_nbr(raw, recovery_scene["items"]).notnull().mean(("y", "x")).compute().to_numpy()
    assert share == pytest.approx([1, 1, 1, 0, 0, 0.5, 0.5])


def test_series_nbr_keep_is_respected(raw, recovery_scene):
    got = series_nbr(raw, recovery_scene["items"], keep=(4, 5, 9)).sel(time="2025-03-18")
    assert bool(got.notnull().all())


def test_series_nbr_nodata_is_nan(recovery_scene):
    """The grid sticks out 200 m past the west tile, where there is no data."""
    out = GeoBox((5, 20), from_origin(358800, 3770400, 20, 20), UTM)
    got = series_nbr(load_series(recovery_scene["items"], out), recovery_scene["items"], keep=tuple(range(12)))
    first = got.isel(time=0).compute()
    assert np.isnan(first.sel(x=slice(None, 359000))).all()
    assert first.sel(x=slice(359000, None)).notnull().all()


def test_series_nbr_date_without_an_item(raw, recovery_scene):
    items = [i for i in recovery_scene["items"] if "20250410" not in i["id"]]
    with pytest.raises(ValueError, match="2025-04-10"):
        series_nbr(raw, items)


# ============================================================ monthly_composite

def test_month_starts():
    got = month_starts(date(2025, 11, 20), date(2026, 2, 3))
    assert [f"{m:%Y-%m-%d}" for m in got] == ["2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01"]


MARCH_TO_JUNE = month_starts(date(2025, 3, 1), date(2025, 6, 30))


def test_composite_is_the_median_of_clear_dates():
    s = stack({"2025-03-01": 0.1, "2025-03-11": 0.2, "2025-03-21": 0.9, "2025-03-31": NAN})
    got = monthly_composite(s, MARCH_TO_JUNE[:1], within=EVERYWHERE)
    assert got["nbr"].isel(month=0).to_numpy() == pytest.approx(np.full((4, 4), 0.2))


def test_composite_cloudy_and_missing_months_are_nan_not_filled():
    s = stack({"2025-03-10": 0.1, "2025-05-10": NAN, "2025-06-10": 0.4})  # April: no scene
    got = monthly_composite(s, MARCH_TO_JUNE, within=EVERYWHERE).compute()
    assert list(got.month.values) == list(MARCH_TO_JUNE.values)
    assert got["valid_fraction"].to_numpy().tolist() == [1, 0, 0, 1]
    assert got["reliable"].to_numpy().tolist() == [True, False, False, True]
    for k in (1, 2):
        assert np.isnan(got["nbr"].isel(month=k)).all()


def test_composite_valid_fraction_counts_only_the_perimeter():
    """Left half is ocean: never clear, and not part of the fire."""
    land = np.zeros((4, 4), bool)
    land[:, 2:] = True
    march = np.where(land, 0.3, NAN)
    march[0, 2] = NAN  # 1 of the 8 land pixels
    got = monthly_composite(stack({"2025-03-10": march}), MARCH_TO_JUNE[:1], within=image(land, dtype=bool))
    assert float(got["valid_fraction"][0]) == pytest.approx(7 / 8)


def test_composite_flags_but_keeps_an_unreliable_month():
    march = np.full((4, 4), NAN)
    march[0] = 0.3  # a quarter
    s = stack({"2025-03-10": march})
    for limit, expected in ((0.25, True), (0.26, False)):
        got = monthly_composite(s, MARCH_TO_JUNE[:1], within=EVERYWHERE, min_valid_frac=limit).compute()
        assert bool(got["reliable"][0]) is expected
        assert got["nbr"].notnull().sum() == 4


def test_composite_does_not_merge_the_same_month_of_two_years():
    s = stack({"2025-03-10": 0.1, "2026-03-10": 0.5})
    got = monthly_composite(s, month_starts(date(2025, 3, 1), date(2026, 3, 31)), within=EVERYWHERE).compute()
    assert got.sizes["month"] == 13
    assert float(got["nbr"].sel(month="2025-03-01")[0, 0]) == pytest.approx(0.1)
    assert float(got["nbr"].sel(month="2026-03-01")[0, 0]) == pytest.approx(0.5)


def test_composite_ignores_other_months_and_keeps_the_last_day():
    s = stack({"2025-02-28": 0.9, "2025-03-31": 0.1, "2025-04-01": 0.9})  # taken at 18:45
    got = monthly_composite(s, MARCH_TO_JUNE[:1], within=EVERYWHERE)
    assert float(got["nbr"][0, 0, 0]) == pytest.approx(0.1)


def test_composite_grid_dtype_and_laziness():
    got = monthly_composite(stack({"2025-03-10": 0.1}), MARCH_TO_JUNE, within=EVERYWHERE)
    assert_lazy(got)
    assert got["nbr"].dims == ("month", "y", "x") and got["nbr"].dtype == np.float32
    assert got.odc.geobox == grid()


def test_composite_rejects_bad_input():
    s = stack({"2025-03-10": 0.1})
    with pytest.raises(TypeError):
        monthly_composite(s, MARCH_TO_JUNE, within=image(1, dtype="uint8"))
    with pytest.raises(ValueError):  # same shape, one pixel to the east
        monthly_composite(s, MARCH_TO_JUNE, within=image(True, grid(x0=360020.0), bool))
    with pytest.raises(ValueError):
        monthly_composite(s, MARCH_TO_JUNE, within=image(False, dtype=bool))
    with pytest.raises(ValueError):
        monthly_composite(s, MARCH_TO_JUNE, within=EVERYWHERE, min_valid_frac=50)


def big_series(n, days, reads):
    """A date's image is made when it is read; ``reads`` records which."""
    def read(k):
        reads.append(k)
        return np.full((n, n), k / 100, "float32")

    box_ = GeoBox((n, n), from_origin(360000, 3770120, 20, 20), UTM)
    data = da.stack([da.from_delayed(dask.delayed(read, pure=False)(k), (n, n), "float32")
                     for k in range(len(days))])
    return xr.DataArray(data, dims=("time", "y", "x"), coords={"time": days, **xr_coords(box_)})


def test_composite_one_month_reads_only_its_dates():
    reads = []
    days = pd.date_range("2025-03-05", "2025-06-30", freq="10D")
    s = big_series(8, days, reads)
    got = monthly_composite(s, MARCH_TO_JUNE, within=wrap_xr(np.ones((8, 8), bool), s.odc.geobox))
    assert reads == [], "building the composite must not read anything"
    got.sel(month="2025-04-01").compute(scheduler="synchronous")
    assert sorted(reads) == [k for k, d in enumerate(days) if d.month == 4]


def test_composite_memory_budget():
    """Two years, 72 dates, a 75 MB stack. Month by month the median needs about 32 MB, however
    long the series is. Loading the stack first, or one chunk along time, needs about 150 MB."""
    n, months = 512, month_starts(date(2025, 1, 1), date(2026, 12, 31))
    days = pd.DatetimeIndex([m + pd.Timedelta(days=d) for m in months for d in (4, 14, 24)])
    tracemalloc.start()
    s = big_series(n, days, [])
    got = monthly_composite(s, months, within=wrap_xr(np.ones((n, n), bool), s.odc.geobox))
    for m in months:
        got.sel(month=m).compute(scheduler="synchronous")
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    assert peak < 60, f"peak {peak:.0f} MB"


# ============================================================ recovery_ratio

def ratio(now, pre=0.6, post=-0.6, **kwargs):
    return recovery_ratio(image(now), image(pre), image(post), **kwargs)


@pytest.mark.parametrize("now, expected", [(-0.6, 0.0), (-0.3, 0.25), (0.0, 0.5), (0.6, 1.0),
                                           (0.9, 1.25), (-0.9, -0.25)])
def test_ratio_is_linear_and_not_clipped(now, expected):
    got = ratio(now)
    assert got.to_numpy() == pytest.approx(np.full((4, 4), expected), abs=1e-6)
    assert got.dtype == np.float32 and got.odc.geobox == grid()


def test_ratio_season_is_taken_out():
    """Unburned land rose by 0.2: 1 - 1.1 / 1.2, not 0.25."""
    assert float(ratio(-0.3, season_now=0.2)[0, 0]) == pytest.approx(1 / 12, abs=1e-6)


def test_ratio_season_already_there_in_the_post_scene():
    """Unburned land had dropped 0.2 by the post scene: the fire took 1.0, not 1.2."""
    assert float(ratio(-0.3, season_post=-0.2)[0, 0]) == pytest.approx(0.1, abs=1e-6)


def test_ratio_undefined_where_nothing_burned():
    post = np.full((4, 4), 0.6 - 0.04)  # lost less than MIN_LOSS
    post[0, 0] = 0.6   # lost nothing: 0 / 0
    post[0, 1] = 0.8   # gained
    post[0, 2] = 0.6 - 0.10
    got = ratio(0.6, post=post).to_numpy()
    assert MIN_LOSS == 0.05
    assert got[0, 2] == pytest.approx(1.0, abs=1e-5)
    got[0, 2] = NAN
    assert np.isnan(got).all()


@pytest.mark.parametrize("which", ["now", "pre", "post"])
def test_ratio_nan_stays_nan(which):
    values = {"now": 0.0, "pre": 0.6, "post": -0.6, which: NAN}
    assert np.isnan(ratio(**values)).all()


def test_ratio_rejects_another_grid():
    with pytest.raises(ValueError):
        recovery_ratio(image(0.0, grid(x0=360020.0)), image(0.6), image(-0.6))


# ============================================================ recovery_by_class
#
#   classes        within (#)     control (c)
#   4 4 2 2        # # # .        . . . .      column 3 is outside the perimeter
#   4 4 2 2        # # # .        . . . .
#   0 0 255 2      # # # .        . . . .
#   255 (all)      . . . .        c c c c

CLASSES = np.array([[4, 4, 2, 2], [4, 4, 2, 2], [0, 0, 255, 2], [255] * 4])
PRE = np.full((4, 4), 0.6)
POST = np.array([[-0.6, -0.6, 0.2, 0.2], [-0.6, -0.6, 0.2, 0.2], [0.52, 0.52, 0.2, 0.2], [0.6] * 4])
NOW = np.array([[-0.3, -0.3, 0.4, 0.9], [0.0, NAN, 0.4, 0.9], [0.7, 0.7, 0.9, 0.9], [0.8, 0.8, 0.8, NAN]])
MARCH = date(2025, 3, 1)


def baseline(post=POST, **changes):
    within = np.zeros((4, 4), bool)
    within[:3, :3] = True
    control = np.zeros((4, 4), bool)
    control[3] = True
    return Baseline(image(PRE), image(post), image(CLASSES, dtype="uint8"),
                    image(within, dtype=bool), image(control, dtype=bool))._replace(**changes)


def rows(now=NOW, base=None, **kwargs):
    df = recovery_by_class(image(now), MARCH, base or baseline(), **kwargs)
    assert list(df.columns) == list(RECOVERY_COLUMNS)
    return df


def test_by_class_whole_fire():
    df = rows()
    assert df["class_id"].tolist() == [0, 2, 4]  # 1 and 3 don't occur, 255 never gets a row
    assert set(df["zone_id"]) == {WHOLE_FIRE_ZONE} and set(df["month"]) == {MARCH}
    df = df.set_index("class_id")
    assert df["n_pixels"].tolist() == [2, 2, 4]  # column 3 is outside
    assert df["valid_fraction"].tolist() == pytest.approx([1, 1, 0.75])
    assert df["median_nbr"].tolist() == pytest.approx([0.7, 0.4, -0.3])
    assert df["recovery"].tolist() == pytest.approx([NAN, 0.5, 0.25], nan_ok=True, abs=1e-6)


def test_by_class_unburned_has_no_recovery():
    """Class 0 lost 0.08: enough for a ratio (> MIN_LOSS), but it isn't burned."""
    assert rows().set_index("class_id").loc[0, ["recovery", "recovery_adjusted"]].isna().all()


def test_by_class_season_from_the_control():
    """Control rose from 0.6 to 0.8. Class 4: 1 - 1.1/1.2; class 2: 1 - 0.4/0.4."""
    df = rows().set_index("class_id")
    assert df["control_nbr"].tolist() == pytest.approx([0.8] * 3)
    assert df["recovery_adjusted"].tolist() == pytest.approx([NAN, 0.0, 1 / 12], nan_ok=True, abs=1e-6)


def test_by_class_season_compares_the_same_control_pixels():
    """Control pixels differ (0.2 .. 0.8) but none changed. The brightest two are cloudy now:
    median(now) - median(pre) would call that a drop of 0.2."""
    pre, post, now = PRE.copy(), POST.copy(), NOW.copy()
    pre[3] = post[3] = [0.2, 0.4, 0.6, 0.8]
    now[3] = [0.2, 0.4, NAN, NAN]
    df = rows(now, baseline(post, nbr_pre=image(pre))).set_index("class_id")
    assert df.loc[4, "control_nbr"] == pytest.approx(0.3)
    assert df.loc[4, "recovery_adjusted"] == pytest.approx(df.loc[4, "recovery"], abs=1e-6)


def test_by_class_season_in_the_post_scene_counts():
    """Control was 0.2 lower in the post scene, and is back at 0.6 now."""
    post, now = POST.copy(), NOW.copy()
    post[3], now[3] = 0.4, 0.6
    df = rows(now, baseline(post)).set_index("class_id")
    assert df.loc[4, "recovery_adjusted"] == pytest.approx(0.1, abs=1e-6)  # 1 - 0.9 / 1.0


def test_by_class_control_under_cloud():
    now = NOW.copy()
    now[3] = NAN
    df = rows(now).set_index("class_id")
    assert df["control_nbr"].isna().all() and df["recovery_adjusted"].isna().all()
    assert df.loc[4, "recovery"] == pytest.approx(0.25, abs=1e-6)


def test_by_class_month_without_a_clear_pixel():
    df = rows(np.full((4, 4), NAN))
    assert df["class_id"].tolist() == [0, 2, 4]
    assert df["valid_fraction"].tolist() == [0, 0, 0]
    assert df["n_pixels"].tolist() == [2, 2, 4]
    assert df[["median_nbr", "control_nbr", "recovery", "recovery_adjusted"]].isna().all(axis=None)


def zones(*pixel_boxes, crs=UTM):
    """Zones from (id, col0, row0, col1, row1) in pixel coordinates."""
    ids = [z[0] for z in pixel_boxes]
    geoms = [box(360000 + 20 * a, 3770120 - 20 * d, 360000 + 20 * c, 3770120 - 20 * b)
             for _, a, b, c, d in pixel_boxes]
    return gpd.GeoDataFrame({"zone_id": ids}, geometry=geoms, crs=crs)


def test_by_class_zones():
    """right covers columns 2-3 (only 2 is in the fire); left stops 0.4 px into column 2."""
    z = zones(("right", 2, 0, 4, 3), ("left", 0, 0, 2.4, 3), ("outside", 3, 0, 4, 3))
    df = rows(zones=z)
    assert list(zip(df["zone_id"], df["class_id"])) == [
        (WHOLE_FIRE_ZONE, 0), (WHOLE_FIRE_ZONE, 2), (WHOLE_FIRE_ZONE, 4),
        ("right", 2), ("left", 0), ("left", 4)]
    right = df[df["zone_id"] == "right"].iloc[0]
    assert right["n_pixels"] == 2
    assert right["recovery"] == pytest.approx(0.5, abs=1e-6)
    assert df["control_nbr"].nunique() == 1


def test_by_class_checks_grid_and_crs():
    with pytest.raises(ValueError):
        recovery_by_class(image(NOW, grid(x0=360020.0)), MARCH, baseline())
    with pytest.raises(CRSMismatchError):
        rows(zones=zones(("a", 0, 0, 2, 2)).to_crs(4326))


def test_by_class_n_classes():
    assert rows(n_classes=3)["class_id"].tolist() == [0, 2]


def test_nodata_class_is_not_a_severity():
    assert NODATA_CLASS not in set(rows()["class_id"])
