"""Phase 11 test gates, part 2: the resumable loop, and the whole chain (offline).

``recovery_scene`` in conftest.py is a fire that recovers on schedule: read the
table above it first.
"""
import logging
import os
import socket
from datetime import date, datetime, timezone
from pathlib import Path

import dask
import dask.array as da
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr, xr_coords
from rasterio.transform import from_origin
from shapely.geometry import box

from burnsev import recovery
from burnsev.batch import FireRun
from burnsev.export import WHOLE_FIRE_ZONE, build_tables, write_tables
from burnsev.load import assert_lazy
from burnsev.pipeline import run
from burnsev.recovery import (
    RECOVERY_COLUMNS,
    Baseline,
    compute_months,
    load_series,
    month_keys,
    month_starts,
    run_recovery,
    series_nbr,
    write_fact_recovery,
)
from burnsev.schema import TABLES
from burnsev.stac import load_items

NAN = float("nan")
FEB_TO_JUNE = (date(2025, 2, 1), date(2025, 6, 30))
REAL_SERIES = Path(__file__).parent / "fixtures" / "stac" / "palisades_series.json"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# ============================================================ compute_months
#
# Three months, 2 x 2 pixels, all class 4 (pre 0.6, post -0.6). Every month is
# "read" by a function that notes it, and can be told to fail.

MONTHS = month_starts(date(2025, 3, 1), date(2025, 5, 31))
KEYS = {m: f"key{k}" for k, m in enumerate(MONTHS)}
GRID = GeoBox((2, 2), from_origin(360000, 3770120, 20, 20), "EPSG:32611")


@pytest.fixture
def base():
    def full(value, dtype):
        return wrap_xr(np.full((2, 2), value, dtype), GRID)

    return Baseline(full(0.6, "float32"), full(-0.6, "float32"), full(4, "uint8"),
                    full(True, bool), full(False, bool))


class Source:
    """A lazy ``monthly`` Dataset that knows which months were read."""

    def __init__(self, values=(-0.3, 0.0, 0.3)):
        self.values, self.reads, self.broken = values, [], None

    def dataset(self):
        def read(k):
            self.reads.append(k)
            if k == self.broken:
                raise OSError("connection reset")
            return np.full((2, 2), self.values[k], "float32")

        nbr = xr.DataArray(
            da.stack([da.from_delayed(dask.delayed(read, pure=False)(k), (2, 2), "float32") for k in range(3)]),
            dims=("month", "y", "x"), coords={"month": MONTHS, **xr_coords(GRID)})
        fraction = nbr.notnull().mean(("y", "x"))
        return xr.Dataset({"nbr": nbr, "valid_fraction": fraction, "reliable": fraction >= 0.5})


def parts(folder):
    return sorted(p.name for p in folder.iterdir())


def test_months_rows_and_part_files(base, tmp_path):
    source = Source()
    got = compute_months(source.dataset(), base, tmp_path / "parts", KEYS)
    assert list(got.columns) == list(RECOVERY_COLUMNS)
    assert list(got.index) == [0, 1, 2]
    assert got["month"].tolist() == [date(2025, 3, 1), date(2025, 4, 1), date(2025, 5, 1)]
    assert got["recovery"].tolist() == pytest.approx([0.25, 0.5, 0.75], abs=1e-6)
    assert parts(tmp_path / "parts") == ["2025-03_key0.parquet", "2025-04_key1.parquet", "2025-05_key2.parquet"]


def test_months_each_is_read_once(base, tmp_path):
    """nbr, valid_fraction and reliable share the same pixels: one compute, one download."""
    source = Source()
    compute_months(source.dataset(), base, tmp_path, KEYS)
    assert source.reads == [0, 1, 2]


def test_months_a_crash_keeps_what_is_done(base, tmp_path):
    """THE gate of this function."""
    source = Source()
    source.broken = 2
    with pytest.raises(OSError, match="connection reset"):
        compute_months(source.dataset(), base, tmp_path, KEYS)
    assert parts(tmp_path) == ["2025-03_key0.parquet", "2025-04_key1.parquet"]

    source.broken, source.reads = None, []
    resumed = compute_months(source.dataset(), base, tmp_path, KEYS)
    assert source.reads == [2], "finished months were downloaded again"
    fresh = compute_months(Source().dataset(), base, tmp_path / "other", KEYS)
    pd.testing.assert_frame_equal(resumed, fresh)


def test_months_a_crash_while_saving_leaves_no_file(base, tmp_path, monkeypatch):
    def half_write(self, path, *args, **kwargs):
        Path(path).write_bytes(b"PAR1 half a file")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", half_write)
    monkeypatch.setattr("pyarrow.parquet.write_table", lambda t, path, *a, **k: half_write(t, path))
    with pytest.raises(OSError, match="disk full"):
        compute_months(Source().dataset(), base, tmp_path, KEYS)
    assert parts(tmp_path) == []


def test_months_new_key_means_new_data(base, tmp_path):
    compute_months(Source().dataset(), base, tmp_path, KEYS)
    source = Source((-0.3, 0.0, 0.6))
    got = compute_months(source.dataset(), base, tmp_path, {**KEYS, MONTHS[2]: "changed"})
    assert source.reads == [2]
    assert got["recovery"].tolist() == pytest.approx([0.25, 0.5, 1.0], abs=1e-6)


def test_months_overwrite(base, tmp_path):
    compute_months(Source().dataset(), base, tmp_path, KEYS)
    source = Source((0.6, 0.6, 0.6))
    got = compute_months(source.dataset(), base, tmp_path, KEYS, overwrite=True)
    assert source.reads == [0, 1, 2]
    assert got["recovery"].tolist() == pytest.approx([1, 1, 1], abs=1e-6)


def test_months_warns_about_unreliable_ones(base, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        got = compute_months(Source((-0.3, NAN, 0.3)).dataset(), base, tmp_path, KEYS)
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 1 and "2025-04" in messages[0]
    assert got["valid_fraction"].tolist() == [1, 0, 1]
    assert np.isnan(got["recovery"][1])


# ============================================================ month_keys (done for you)

def test_a_new_scene_changes_only_its_month():
    def item(i, day):
        return {"id": i, "properties": {"datetime": f"{day}T18:45:00Z"}}

    items = [item("a", "2025-03-08"), item("b", "2025-05-08")]
    before = month_keys(items, MONTHS, {"keep": (4, 5)})
    after = month_keys([*items, item("c", "2025-05-18")], MONTHS, {"keep": (4, 5)})
    assert [before[m] == after[m] for m in MONTHS] == [True, True, False]
    assert set(month_keys(items, MONTHS, {"keep": (4, 5, 7)}).values()).isdisjoint(before.values())


# ============================================================ the whole chain

@pytest.fixture
def fire(recovery_config):
    """The Phase 5 run that Phase 11 starts from."""
    return FireRun(recovery_config, run(recovery_config, now=datetime(2026, 12, 25, tzinfo=timezone.utc)), 1.0)


def recover(fire, **kwargs):
    return run_recovery(fire.config, *FEB_TO_JUNE, **kwargs)


def curve(fact, class_id, column, zone_id=WHOLE_FIRE_ZONE):
    pick = fact[(fact["class_id"] == class_id) & (fact["zone_id"] == zone_id)]
    return pick.sort_values("month")[column].tolist()


def test_known_recovery_comes_back(fire):
    """THE gate: the schedule in conftest.py, through every step. Feb, Mar, Apr, May, Jun."""
    fact = recover(fire)
    assert set(fact["class_id"]) == {2, 4}
    assert curve(fact, 4, "recovery") == pytest.approx([0, 0.25, NAN, NAN, 0.5], abs=2e-3, nan_ok=True)
    assert curve(fact, 2, "recovery") == pytest.approx([0, 0.5, NAN, NAN, 1.0], abs=4e-3, nan_ok=True)
    assert curve(fact, 4, "valid_fraction") == [1, 1, 0, 0, 1]
    assert curve(fact, 4, "median_nbr") == pytest.approx([-0.6, -0.3, NAN, NAN, 0], abs=1e-3, nan_ok=True)


def test_spring_is_not_recovery(fire):
    """March: control up 0.2. Class 4 falls from 0.25 to 0.083, class 2 from 0.5 to 0."""
    fact = recover(fire)
    assert curve(fact, 4, "control_nbr") == pytest.approx([0.6, 0.8, NAN, NAN, 0.6], abs=1e-3, nan_ok=True)
    assert curve(fact, 4, "recovery_adjusted") == pytest.approx([0, 1 / 12, NAN, NAN, 0.5], abs=2e-3, nan_ok=True)
    assert curve(fact, 2, "recovery_adjusted") == pytest.approx([0, 0, NAN, NAN, 1.0], abs=5e-3, nan_ok=True)


def test_series_lands_on_the_phase_4_pixels(fire, monkeypatch):
    """The padded grid, cut back by its margin, IS the grid of severity.tif. And nothing was read early."""
    seen, real = {}, recovery.compute_months

    def spy(monthly, base, *args, **kwargs):
        seen.update(monthly=monthly, base=base)
        return real(monthly, base, *args, **kwargs)

    monkeypatch.setattr(recovery, "compute_months", spy)
    recover(fire, margin_px=30)
    assert_lazy(seen["monthly"])
    grid = seen["monthly"].odc.geobox
    assert grid == seen["base"].classes.odc.geobox
    phase4 = recovery.open_classes(fire.result.severity_path).odc.geobox
    assert grid[30:-30, 30:-30] == phase4


def test_pixel_counts_match_phase_4_areas(fire):
    """Both sides count the same pixels: 20 m x 20 m = 0.04 ha."""
    fact = recover(fire)
    for class_id in (2, 4):
        assert curve(fact, class_id, "n_pixels")[0] * 0.04 == pytest.approx(fire.result.report.hectares[class_id])


def test_second_run_reads_nothing(fire, monkeypatch):
    first = recover(fire)
    monkeypatch.setattr(recovery, "recovery_by_class",
                        lambda *a, **k: pytest.fail("a finished month was computed again"))
    pd.testing.assert_frame_equal(recover(fire), first)


def tracts(aoi_utm):
    """Two halves of the AOI, split like the fire (x = 360500), and one 5 km away. In NAD83."""
    x0, y0, x1, y1 = aoi_utm.buffer(50).total_bounds
    return gpd.GeoDataFrame(
        {"zone_id": ["W", "E", "FAR"], "zone_type": "t", "name": ["West", "East", "Far"], "area_ha": 1.0},
        geometry=[box(x0, y0, 360500, y1), box(360500, y0, x1, y1), box(x1 + 5000, y0, x1 + 5500, y1)],
        crs=aoi_utm.crs).to_crs(4269)


def test_zones(fire, recovery_scene):
    fact = recover(fire, zones=tracts(recovery_scene["aoi_utm"]))
    june = fact[fact["month"] == date(2025, 6, 1)]
    assert sorted(zip(june["zone_id"], june["class_id"])) == [("E", 2), ("W", 4), (WHOLE_FIRE_ZONE, 2), (WHOLE_FIRE_ZONE, 4)]
    assert curve(fact, 4, "recovery", "W") == pytest.approx([0, 0.25, NAN, NAN, 0.5], abs=2e-3, nan_ok=True)


# ============================================================ fact_recovery.parquet

def test_table_keeps_the_contract(fire, recovery_scene, tmp_path):
    zones = tracts(recovery_scene["aoi_utm"])
    write_tables(build_tables([fire], zones), tmp_path)
    path = write_fact_recovery(recover(fire, zones=zones), tmp_path)
    assert path == tmp_path / "fact_recovery.parquet"
    got = pd.read_parquet(path)
    assert list(got.columns) == TABLES["fact_recovery"].schema.names
    assert len(got) == 5 * 4  # months x (2 whole-fire rows + W + E)
    assert set(got["class_key"]) == {"dnbr_effis:2", "dnbr_effis:4"}


def test_table_needs_its_dimensions(fire, recovery_scene, tmp_path):
    """Zones in the fact table but not in dim_zone: refuse, write nothing."""
    write_tables(build_tables([fire]), tmp_path)
    with pytest.raises(ValueError, match="fact_recovery.zone_id"):
        write_fact_recovery(recover(fire, zones=tracts(recovery_scene["aoi_utm"])), tmp_path)
    assert not os.path.exists(tmp_path / "fact_recovery.parquet")


# ============================================================ real items, metadata only

@pytest.mark.skipif(not REAL_SERIES.exists(), reason="run scripts/save_series_fixture.py first")
def test_real_series_builds_offline():
    items = load_items(REAL_SERIES)
    grid = GeoBox((553, 858), from_origin(344420, 3777560, 20, 20), "EPSG:32611")  # Palisades
    series = series_nbr(load_series(items, grid), items)
    assert series.odc.geobox == grid
    assert series.sizes["time"] == len({i["properties"]["datetime"][:10] for i in items}) >= 6
